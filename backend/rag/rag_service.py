import json
import os
import re
import time
from functools import lru_cache
from pathlib import Path
from typing import Optional

from fastapi import HTTPException
from langchain_core.prompts import PromptTemplate
from langchain_openai import ChatOpenAI
from pydantic import BaseModel
from sqlalchemy.orm import Session

from backend.models import ChatHistory
from backend.pdf_utils import create_highlighted_pdf
from backend.services.document_service import (
    get_document_by_filename,
    get_document_by_id,
    get_document_by_original_filename,
    get_documents_by_ids,
)

from . import config
from .chunking import get_policy_chunks
from .logging_utils import logger, log_event
from .normalization import normalize_conversation_id, normalize_document_id, source_name
from .query_processing import build_query_profile
from .ranking import (
    best_entry_similarity,
    candidate_debug_payload,
    candidate_similarity_payload,
    ensure_required_policy_context,
    has_sufficient_topic_match,
    scored_candidate_entries,
)
from .retrieval import vector_tier_candidates
from .vector_store import (
    _env_float,
    embedding_model_name,
    get_embeddings,
    get_active_document_ids_snapshot,
    get_retrieval_vector_db,
    get_vector_db,
    get_vector_documents_snapshot,
    get_vector_metadata_keys_snapshot,
    get_vector_metadata_types_snapshot,
    vector_collection_count,
)

template = """
You are a professional HR and policy assistant.
Answer ONLY from the retrieved context.
Extract exact facts only from the provided document chunks.
Do not infer, guess, generalize, or use outside knowledge.
If retrieved context is available, answer using the best supported details from it.
Reply exactly: Answer not found in available documents. only when no relevant retrieved context is available.
Prefer the highest-similarity chunks and prefer definitions or numeric facts when the question asks for counts.
Keep the answer clean, natural, structured, and professional.
Do not sound like a debug tool or extraction engine.
Do not repeat the user's question.
Do not use labels like "Answer:", "Question 1", or numbered question restatements.
Start with the direct answer, then add a short explanation only if it improves clarity.
For procedures, requirements, or multi-step instructions, use short bullet points.
Use brief section headings such as **Privilege Leave entitlement** only when they make the response easier to read.
Do not include a Sources section in the answer body.

Context:
{context}

Question:
{question}

Answer:
"""

prompt = PromptTemplate(template=template, input_variables=["context", "question"])


def format_answer_prompt(context: str, question: str) -> str:
    return prompt.format(context=context, question=question)


def bump_vector_cache_version():
    config.VECTOR_CACHE_VERSION += 1
    config.VECTOR_SYNC_VALIDATED = False
    config.VECTOR_FILTERS_BROKEN = False
    build_query_profile.cache_clear()
    _retrieve_documents_cached.cache_clear()
    get_policy_chunks.cache_clear()
    get_vector_db.cache_clear()
    get_retrieval_vector_db.cache_clear()
    get_vector_documents_snapshot.cache_clear()
    get_active_document_ids_snapshot.cache_clear()
    get_vector_metadata_keys_snapshot.cache_clear()
    get_vector_metadata_types_snapshot.cache_clear()


@lru_cache(maxsize=128)
def _retrieve_documents_cached(
    question: str,
    user_role: str,
    scope: str,
    document_id: str,
    user_id: str,
    cache_version: int,
):
    _ = cache_version
    profile = build_query_profile(question)
    retrieval_started = time.perf_counter()
    user_matches = []
    company_matches = []
    collection_matches = []
    final_matches = []
    retrieval_path = "empty"
    user_best_similarity = 0.0
    company_best_similarity = 0.0
    collection_best_similarity = 0.0
    user_doc_total = 0
    company_doc_total = 0
    search_path = []
    collection_count = vector_collection_count()

    def search_accessible_documents(scope_value: str, search_document_id: str = ""):
        nonlocal user_matches
        nonlocal company_matches
        nonlocal collection_matches
        nonlocal final_matches
        nonlocal retrieval_path
        nonlocal user_best_similarity
        nonlocal company_best_similarity
        nonlocal collection_best_similarity
        nonlocal user_doc_total
        nonlocal company_doc_total

        if scope_value == "company":
            if search_document_id:
                search_path.append("company-document")
            else:
                search_path.append("company")

            company_matches = vector_tier_candidates(
                question,
                "company",
                user_role,
                scope_value,
                search_document_id,
                user_id,
            )
            company_best_similarity = best_entry_similarity(
                scored_candidate_entries(
                    question,
                    company_matches,
                    strict_scope=bool(search_document_id),
                )
            )
            company_doc_total = len(
                {
                    normalize_document_id(document.metadata.get("document_id"))
                    for document, _score in company_matches
                }
            )
            final_matches = company_matches[:config.TOP_K_RESULTS]
            retrieval_path = (
                "company-document"
                if final_matches and search_document_id
                else ("company" if final_matches else "empty")
            )

            if not final_matches and search_document_id:
                search_path.append("company")
                company_matches = vector_tier_candidates(
                    question,
                    "company",
                    user_role,
                    scope_value,
                    "",
                    user_id,
                )
                company_best_similarity = best_entry_similarity(
                    scored_candidate_entries(question, company_matches)
                )
                final_matches = company_matches[:config.TOP_K_RESULTS]
                if final_matches:
                    retrieval_path = "company"

            if not final_matches and collection_count > 0:
                search_path.append("collection")
                collection_matches = vector_tier_candidates(
                    question,
                    "collection",
                    user_role,
                    scope_value,
                    search_document_id,
                    user_id,
                )
                collection_best_similarity = best_entry_similarity(
                    scored_candidate_entries(question, collection_matches)
                )
                final_matches = collection_matches[:config.TOP_K_RESULTS]
                if final_matches:
                    retrieval_path = "collection-fallback"
            return

        search_path.append("user")
        user_matches = vector_tier_candidates(
            question,
            "user",
            user_role,
            scope_value,
            search_document_id,
            user_id,
        )
        user_best_similarity = best_entry_similarity(
            scored_candidate_entries(question, user_matches)
        )
        user_doc_total = len(
            {
                normalize_document_id(document.metadata.get("document_id"))
                for document, _score in user_matches
            }
        )

        if has_sufficient_topic_match(
            question,
            user_matches,
            minimum_similarity=config.USER_TIER_SIMILARITY_THRESHOLD,
        ):
            final_matches = user_matches[:config.TOP_K_RESULTS]
            retrieval_path = "user-first"

        search_path.append("company")
        company_matches = vector_tier_candidates(
            question,
            "company",
            user_role,
            scope_value,
            search_document_id,
            user_id,
        )
        company_best_similarity = best_entry_similarity(
            scored_candidate_entries(question, company_matches)
        )
        company_doc_total = len(
            {
                normalize_document_id(document.metadata.get("document_id"))
                for document, _score in company_matches
            }
        )

        if not final_matches and has_sufficient_topic_match(question, company_matches):
            final_matches = company_matches[:config.TOP_K_RESULTS]
            retrieval_path = "company-second"

        if not final_matches and collection_count > 0:
            search_path.append("collection")
            collection_matches = vector_tier_candidates(
                question,
                "collection",
                user_role,
                scope_value,
                search_document_id,
                user_id,
            )
            collection_best_similarity = best_entry_similarity(
                scored_candidate_entries(question, collection_matches)
            )
            final_matches = collection_matches[:config.TOP_K_RESULTS]
            if final_matches:
                retrieval_path = "collection-third"

    log_event(
        "QUERY_TEXT",
        question=question[:200],
        normalized_question=profile["normalized_question"],
        scope=scope,
        document_id=document_id,
        user_id=user_id,
    )
    log_event(
        "QUERY_PROFILE",
        question=question[:200],
        scope=scope,
        document_id=document_id,
        user_id=user_id,
        expanded_terms=list(profile["query_terms"]),
        required_policy_domains=list(profile["required_policy_domains"]),
        prefer_company_policy=profile["prefer_company_policy"],
        top_k=config.TOP_K_CANDIDATES,
    )

    try:
        if scope == "my-document":
            search_path.append("document")
            document_matches = vector_tier_candidates(
                question,
                "document",
                user_role,
                scope,
                document_id,
                user_id,
            )
            document_best_similarity = best_entry_similarity(
                scored_candidate_entries(
                    question,
                    document_matches,
                    strict_scope=True,
                )
            )

            if document_matches and document_best_similarity >= config.DOCUMENT_SCOPE_HINT_SIMILARITY_THRESHOLD:
                final_matches = document_matches[:config.TOP_K_RESULTS]
                retrieval_path = "document"
            else:
                log_event(
                    "DOCUMENT_SCOPE_RELAXED",
                    question=question[:200],
                    scope=scope,
                    document_id=document_id,
                    user_id=user_id,
                    result_count=len(document_matches),
                    best_similarity=round(document_best_similarity, 4),
                    threshold=config.DOCUMENT_SCOPE_HINT_SIMILARITY_THRESHOLD,
                    reason="low-similarity" if document_matches else "no-document-match",
                )
                search_accessible_documents("all", "")
                if final_matches:
                    retrieval_path = f"document-hint-relaxed-{retrieval_path}"
        elif scope == "company":
            search_accessible_documents(scope, document_id)
        else:
            search_accessible_documents(scope, document_id)
    except Exception as exc:
        log_event(
            "retrieval_vector_failure",
            question=question,
            scope=scope,
            document_id=document_id,
            user_id=user_id,
            detail=str(exc),
        )
        final_matches = []
        retrieval_path = "empty"

    validated_matches = ensure_required_policy_context(
        question,
        final_matches,
        company_matches,
        collection_matches,
    )
    if list(validated_matches) != list(final_matches):
        retrieval_path = f"{retrieval_path}-policy-validated"
        log_event(
            "POLICY_CONTEXT_ENFORCED",
            question=question[:200],
            scope=scope,
            document_id=document_id,
            user_id=user_id,
            required_policy_domains=list(profile["required_policy_domains"]),
            promoted_scores=candidate_similarity_payload(scored_candidate_entries(question, validated_matches)),
        )
    final_matches = validated_matches

    active_document_ids = get_active_document_ids_snapshot()
    final_matches = [
        (document, score)
        for document, score in final_matches
        if not normalize_document_id(document.metadata.get("document_id"))
        or normalize_document_id(document.metadata.get("document_id")) in active_document_ids
    ]

    final_documents = [document for document, _score in final_matches[:config.TOP_K_RESULTS]]
    selected_entries = scored_candidate_entries(question, final_matches)

    final_context_length = sum(len(document.page_content or "") for document in final_documents)
    retrieval_elapsed_ms = round((time.perf_counter() - retrieval_started) * 1000, 2)

    log_event(
        "RETRIEVAL_SEARCH_PATH",
        question=question[:200],
        scope=scope,
        document_id=document_id,
        user_id=user_id,
        user_doc_count=user_doc_total,
        company_doc_count=company_doc_total,
        collection_count=collection_count,
        path=search_path or [retrieval_path],
        retrieval_path=retrieval_path,
    )
    log_event(
        "DOCUMENTS_RETRIEVED",
        question=question[:200],
        scope=scope,
        document_id=document_id,
        user_id=user_id,
        retrieval_path=retrieval_path,
        documents=candidate_debug_payload(final_matches, limit=config.TOP_K_RESULTS),
    )

    log_event(
        "SIMILARITY_SCORES",
        question=question[:200],
        scope=scope,
        document_id=document_id,
        user_id=user_id,
        user_best_similarity=round(user_best_similarity, 4),
        company_best_similarity=round(company_best_similarity, 4),
        collection_best_similarity=round(collection_best_similarity, 4),
        final_scores=candidate_similarity_payload(
            selected_entries,
            limit=config.TOP_K_RESULTS,
        ),
    )
    log_event(
        "FINAL_CHUNKS",
        question=question[:200],
        scope=scope,
        document_id=document_id,
        user_id=user_id,
        path=retrieval_path,
        count=len(final_documents),
        document_ids=[
            normalize_document_id(document.metadata.get("document_id"))
            for document in final_documents
        ],
    )
    log_event(
        "CHUNKS_SELECTED",
        question=question[:200],
        scope=scope,
        document_id=document_id,
        user_id=user_id,
        path=retrieval_path,
        chunks=candidate_debug_payload(final_matches, limit=config.TOP_K_RESULTS),
    )

    log_event(
        "FILTERED_RESULTS_COUNT",
        question=question[:200],
        scope=scope,
        document_id=document_id,
        user_id=user_id,
        path=retrieval_path,
        count=len(final_documents),
    )
    log_event(
        "RETRIEVAL_TIME",
        question=question[:200],
        scope=scope,
        document_id=document_id,
        user_id=user_id,
        path=retrieval_path,
        elapsed_ms=retrieval_elapsed_ms,
        user_doc_count=user_doc_total,
        company_doc_count=company_doc_total,
        user_vector_count=len(user_matches),
        company_vector_count=len(company_matches),
        collection_vector_count=len(collection_matches),
        final_chunks=len(final_documents),
        final_context_length=final_context_length,
    )
    log_event(
        "RETRIEVAL_TIME_MS",
        question=question[:200],
        scope=scope,
        document_id=document_id,
        user_id=user_id,
        path=retrieval_path,
        elapsed_ms=retrieval_elapsed_ms,
        user_doc_count=user_doc_total,
        company_doc_count=company_doc_total,
        user_vector_count=len(user_matches),
        company_vector_count=len(company_matches),
        collection_vector_count=len(collection_matches),
        final_chunks=len(final_documents),
        final_context_length=final_context_length,
    )
    return tuple(final_documents)


def retrieve_documents(
    question: str,
    user_role: str,
    scope: str = "company",
    document_id: str = "",
    user_id: str = "",
):
    return list(
        _retrieve_documents_cached(
            question,
            user_role,
            scope,
            normalize_document_id(document_id),
            normalize_document_id(user_id),
            config.VECTOR_CACHE_VERSION,
        )
    )


def verify_document_embeddings(document_id):
    normalized_document_id = normalize_document_id(document_id)
    chunk_count = sum(
        1
        for chunk in get_policy_chunks()
        if normalize_document_id(chunk.metadata.get("document_id")) == normalized_document_id
    )

    vector_entries = 0
    vector_ready = False

    try:
        vector_db = get_vector_db()
        records = vector_db._collection.get(
            where={"document_id": normalized_document_id},
            include=["metadatas"],
        )
        vector_entries = len(records.get("ids", []))
        vector_ready = vector_entries > 0
    except Exception:
        vector_entries = 0

    return {
        "document_id": normalized_document_id,
        "chunk_count": chunk_count,
        "vector_entries": vector_entries,
        "ready": chunk_count > 0 and vector_ready,
    }


@lru_cache(maxsize=1)
def get_llm():
    api_key = os.getenv("OPENAI_API_KEY")
    base_url = os.getenv("OPENAI_API_BASE")
    if not api_key or not base_url:
        raise HTTPException(status_code=503, detail="Language model is not configured.")

    try:
        return ChatOpenAI(
            model="meta-llama/llama-3-8b-instruct",
            temperature=0.0,
            top_p=0.1,
            frequency_penalty=0,
            presence_penalty=0,
            streaming=True,
            api_key=api_key,
            base_url=base_url,
            timeout=_env_float("LLM_TIMEOUT_SECONDS", config.LLM_TIMEOUT_SECONDS),
            max_retries=max(int(os.getenv("LLM_MAX_RETRIES", str(config.LLM_MAX_RETRIES))), 0),
        )
    except Exception as exc:
        raise HTTPException(
            status_code=503,
            detail=f"Language model is unavailable: {exc}",
        ) from exc


class Query(BaseModel):
    question: Optional[str] = ""
    scope: Optional[str] = "all"
    document_id: Optional[str] = ""
    conversation_id: Optional[str] = ""
    conversation_title: Optional[str] = ""


def query_scope(data: Query):
    scope = (data.scope or "all").strip().lower()

    if scope not in {"all", "company", "my-document"}:
        scope = "all"

    document_id = normalize_document_id(data.document_id)

    if scope == "my-document" and not document_id:
        scope = "company"

    return scope, document_id


def page_number(document):
    if not document:
        return None

    page = document.metadata.get("page")
    return page + 1 if isinstance(page, int) else None


def document_record_for_result(document, db: Session | None = None, record_map=None):
    if not document:
        return None

    try:
        document_id = normalize_document_id(document.metadata.get("document_id"))

        if record_map and document_id in record_map:
            return record_map[document_id]

        if document_id:
            record = get_document_by_id(document_id, db=db)
            if record:
                return record

        source = document.metadata.get("source")
        if source:
            source_name = Path(source).name
            return get_document_by_filename(source_name, db=db) or get_document_by_original_filename(
                source_name,
                db=db,
            )
    except Exception:
        logger.exception("Could not resolve document metadata for query result.")

    return None


def document_record_map(documents, db: Session | None = None):
    document_ids = {
        normalize_document_id(document.metadata.get("document_id"))
        for document in documents or []
        if document
    }
    document_ids.discard("")

    if not document_ids:
        return {}

    try:
        return get_documents_by_ids(document_ids, db=db)
    except Exception:
        logger.exception("Could not bulk-load document metadata for query results.")
        return {}


def resolved_document_name(document, document_record=None):
    if document_record and document_record.original_filename:
        return document_record.original_filename

    if not document:
        return None

    return document.metadata.get("source_name") or source_name(document.metadata.get("source"))


def resolved_source_link(document, document_record=None):
    if document_record and document_record.url:
        return document_record.url

    if not document:
        return None

    return document.metadata.get("source_url") or None


def document_details(document, db: Session | None = None):
    return document_details_with_options(document, db=db, with_highlight=True)


def document_details_with_options(document, db: Session | None = None, with_highlight: bool = True):
    if not document:
        return {
            "document_name": None,
            "document_id": None,
            "page_number": None,
            "highlighted_pdf_path": None,
            "highlight_boxes": [],
            "source_link": None,
        }

    document_record = document_record_for_result(document, db=db)
    highlighted_pdf_path, highlight_boxes = None, []
    if with_highlight:
        try:
            highlighted_pdf_path, highlight_boxes = create_highlighted_pdf(
                document.metadata.get("source", ""),
                document.metadata.get("page", 0),
                document.page_content,
            )
        except Exception:
            highlighted_pdf_path, highlight_boxes = None, []

    return {
        "document_name": resolved_document_name(document, document_record),
        "document_id": normalize_document_id(
            document.metadata.get("document_id") or getattr(document_record, "id", "")
        ),
        "page_number": page_number(document),
        "highlighted_pdf_path": highlighted_pdf_path or resolved_source_link(document, document_record),
        "highlight_boxes": highlight_boxes,
        "source_link": resolved_source_link(document, document_record),
    }


def sources_payload(documents, db: Session | None = None):
    if not documents:
        return []

    record_map = document_record_map(documents, db=db)
    resolved = {
        resolved_document_name(
            document,
            document_record_for_result(document, db=db, record_map=record_map),
        )
        for document in documents
        if document
    }
    return sorted(source for source in resolved if source)


def response_headers(details, sources):
    return {
        "X-Document-Name": details["document_name"] or "",
        "X-Document-Id": details["document_id"] or "",
        "X-Page-Number": str(details["page_number"] or ""),
        "X-Highlighted-Pdf-Path": details["highlighted_pdf_path"] or "",
        "X-Source-Link": details["source_link"] or "",
        "X-Highlight-Boxes": json.dumps(details["highlight_boxes"]),
        "X-Sources": json.dumps(sources),
    }


def default_conversation_title(question: str) -> str:
    normalized = re.sub(r"\s+", " ", (question or "").strip())

    if not normalized:
        return "New chat"

    return normalized[:255]


def resolve_conversation_title(title: str, question: str) -> str:
    normalized = re.sub(r"\s+", " ", (title or "").strip())
    return normalized[:255] if normalized else default_conversation_title(question)


def save_chat_history(
    db: Session,
    user_id: int,
    question: str,
    answer: str,
    details,
    *,
    conversation_id: str = "",
    conversation_title: str = "",
):
    chat = ChatHistory(
        user_id=user_id,
        conversation_id=normalize_conversation_id(conversation_id) or f"legacy:{int(time.time() * 1000)}:{user_id}",
        conversation_title=resolve_conversation_title(conversation_title, question),
        question=question,
        answer=answer,
        document_name=details["document_name"],
        page_number=details["page_number"],
    )
    db.add(chat)
    db.commit()
