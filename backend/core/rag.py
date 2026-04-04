import json
import logging
import os
import re
import shutil
import time
from functools import lru_cache
from logging.handlers import RotatingFileHandler
from pathlib import Path
from threading import RLock
from typing import Optional

from fastapi import HTTPException
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma
from langchain_core.prompts import PromptTemplate
from langchain_openai import ChatOpenAI
from langchain_text_splitters import RecursiveCharacterTextSplitter
from pydantic import BaseModel
from sqlalchemy.orm import Session

from backend.db import SessionLocal
from backend.models import ChatHistory, Document
from backend.pdf_utils import (
    create_highlighted_pdf,
    finalize_embedding_metadata,
    load_documents_from_storage,
)
from backend.services.document_service import (
    get_document_by_filename,
    get_document_by_id,
    get_documents_by_ids,
    get_document_by_original_filename,
)

logger = logging.getLogger(__name__)
RAG_LOG_PATH = Path("rag.log")
VECTOR_DB_DIR = "vector_db"
VECTOR_COLLECTION_NAME = "docktalk_assistant"
TOP_K_CANDIDATES = 18
TOP_K_RESULTS = 10
RAW_VECTOR_LOG_LIMIT = 10
VECTOR_DB_LOCK = RLock()
VECTOR_CACHE_VERSION = 0
VECTOR_SYNC_VALIDATED = False
VECTOR_FILTERS_BROKEN = False
MANAGEMENT_ROLE_ALIASES = {"management", "admin", "hr"}
QUERY_STOPWORDS = {
    "about",
    "does",
    "from",
    "have",
    "into",
    "only",
    "policy",
    "section",
    "tell",
    "that",
    "their",
    "there",
    "these",
    "this",
    "what",
    "when",
    "where",
    "which",
    "with",
    "your",
}

template = """
You are a company document assistant.
Answer only using the retrieved context.
Prefer context from the most relevant source filename/topic for the question.
If the answer is not clearly present in the context, say exactly: Not found in indexed documents.

Context:
{context}

Question:
{question}

Answer:
"""

prompt = PromptTemplate(template=template, input_variables=["context", "question"])


def format_answer_prompt(context: str, question: str) -> str:
    return prompt.format(context=context, question=question)


def configure_rag_logging():
    root_logger = logging.getLogger()

    if not root_logger.handlers:
        logging.basicConfig(level=logging.INFO)

    if any(
        isinstance(handler, RotatingFileHandler)
        and Path(getattr(handler, "baseFilename", "")).name == RAG_LOG_PATH.name
        for handler in root_logger.handlers
    ):
        return

    file_handler = RotatingFileHandler(
        RAG_LOG_PATH,
        maxBytes=2 * 1024 * 1024,
        backupCount=3,
        encoding="utf-8",
    )
    file_handler.setLevel(logging.INFO)
    file_handler.setFormatter(
        logging.Formatter("%(asctime)s %(levelname)s %(name)s %(message)s")
    )
    root_logger.addHandler(file_handler)


def log_event(event: str, **payload):
    logger.info("%s | %s", event, json.dumps(payload, default=str))


def bump_vector_cache_version():
    global VECTOR_CACHE_VERSION, VECTOR_SYNC_VALIDATED, VECTOR_FILTERS_BROKEN
    VECTOR_CACHE_VERSION += 1
    VECTOR_SYNC_VALIDATED = False
    VECTOR_FILTERS_BROKEN = False
    _retrieve_documents_cached.cache_clear()


def normalize_document_id(value) -> str:
    if value is None:
        return ""

    return str(value).strip()


def normalize_role(role) -> str:
    value = getattr(role, "value", role)

    if value is None:
        return "employee"

    normalized = str(value).strip().lower()
    return "management" if normalized in MANAGEMENT_ROLE_ALIASES else "employee"


def combine_filters(*filters):
    clauses = [item for item in filters if item]

    if not clauses:
        return None

    if len(clauses) == 1:
        return clauses[0]

    return {"$and": clauses}


def source_name(source: str) -> str:
    if not source:
        return ""

    file_name = Path(source).name
    return re.sub(r"^\d{10,}_", "", file_name)


def normalize_text(value: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", (value or "").lower()).strip()


def extract_terms(value: str):
    return [term for term in normalize_text(value).split() if len(term) > 2]


def significant_terms(value: str):
    return [term for term in extract_terms(value) if term not in QUERY_STOPWORDS]


def _flexible_phrase_match(terms, normalized_text: str, *, gap_limit: int = 2) -> bool:
    if len(terms) < 2 or not normalized_text:
        return False

    pattern = rf"\b{re.escape(terms[0])}\b"

    for term in terms[1:]:
        pattern += rf"(?:\s+\w+){{0,{gap_limit}}}\s+\b{re.escape(term)}\b"

    return re.search(pattern, normalized_text) is not None


def phrase_match_size(query_terms, normalized_text: str, *, gap_limit: int = 2) -> int:
    if len(query_terms) < 2 or not normalized_text:
        return 0

    max_size = min(4, len(query_terms))

    for size in range(max_size, 1, -1):
        for start in range(0, len(query_terms) - size + 1):
            if _flexible_phrase_match(query_terms[start:start + size], normalized_text, gap_limit=gap_limit):
                return size

    return 0


def infer_access_from_source(source: str) -> str:
    normalized_source = normalize_text(source_name(source))
    management_keywords = ["security", "confidential", "admin", "management"]

    if any(keyword in normalized_source for keyword in management_keywords):
        return "management"

    return "employee"


def annotate_documents(documents):
    for document in documents:
        source = document.metadata.get("source", "")
        document.metadata["source_name"] = document.metadata.get("source_name") or source_name(source)
        document.metadata["access"] = infer_access_from_source(source)
        document.metadata["filename"] = (
            document.metadata.get("filename")
            or document.metadata.get("document_filename")
            or source
        )
        document.metadata["document_id"] = normalize_document_id(document.metadata.get("document_id"))
        document.metadata["document_filename"] = document.metadata.get("document_filename") or source
        document.metadata["user_id"] = normalize_document_id(document.metadata.get("user_id"))
        document.metadata["uploaded_by"] = normalize_document_id(
            document.metadata.get("uploaded_by") or document.metadata.get("user_id")
        )
        document.metadata["document_scope"] = document.metadata.get("document_scope") or "policy"
        document.metadata["document_type"] = (
            document.metadata.get("document_type") or document.metadata["document_scope"]
        )
    return documents


def add_access_metadata(chunks):
    for chunk in chunks:
        source = chunk.metadata.get("source", "")
        chunk.metadata["source_name"] = chunk.metadata.get("source_name") or source_name(source)
        chunk.metadata["access"] = chunk.metadata.get("access", infer_access_from_source(source))
        chunk.metadata["filename"] = (
            chunk.metadata.get("filename")
            or chunk.metadata.get("document_filename")
            or source
        )
        chunk.metadata["document_id"] = normalize_document_id(chunk.metadata.get("document_id"))
        chunk.metadata["document_filename"] = chunk.metadata.get("document_filename") or source
        chunk.metadata["user_id"] = normalize_document_id(chunk.metadata.get("user_id"))
        chunk.metadata["uploaded_by"] = normalize_document_id(
            chunk.metadata.get("uploaded_by") or chunk.metadata.get("user_id")
        )
        chunk.metadata["document_scope"] = chunk.metadata.get("document_scope") or "policy"
        chunk.metadata["document_type"] = (
            chunk.metadata.get("document_type") or chunk.metadata["document_scope"]
        )
    return chunks


def split_policy_documents(documents):
    documents = annotate_documents(documents)
    splitter = RecursiveCharacterTextSplitter(chunk_size=800, chunk_overlap=120)
    chunks = splitter.split_documents(documents)
    return add_access_metadata(chunks)


def load_policy_documents():
    return load_documents_from_storage()


def load_policy_chunks():
    documents, loaded_filenames, failed_filenames = load_policy_documents()
    chunks = split_policy_documents(documents)
    return finalize_embedding_metadata(chunks, loaded_filenames, failed_filenames)


@lru_cache(maxsize=1)
def get_policy_chunks():
    return tuple(load_policy_chunks())


def get_access_filter(role: str):
    if normalize_role(role) == "management":
        return {"$or": [{"access": "employee"}, {"access": "management"}]}

    return {"access": "employee"}


def policy_filter():
    return {"document_scope": "policy"}


def document_filter(document_id: str, user_id: str = ""):
    filters = [{"document_id": normalize_document_id(document_id)}]

    if user_id:
        filters.append({"user_id": normalize_document_id(user_id)})

    return combine_filters(*filters)


def all_documents_filter(user_role: str, user_id: str = ""):
    if normalize_role(user_role) == "management":
        return get_access_filter(user_role)

    visibility_filter = {"$or": [{"document_scope": "policy"}]}

    normalized_user_id = normalize_document_id(user_id)
    if normalized_user_id:
        visibility_filter["$or"].append({"uploaded_by": normalized_user_id})
        visibility_filter["$or"].append({"user_id": normalized_user_id})

    return combine_filters(get_access_filter(user_role), visibility_filter)


def matches_chunk_scope(
    chunk,
    user_role: str,
    scope: str,
    document_id: str = "",
    user_id: str = "",
):
    access = chunk.metadata.get("access")
    accessible_access = {"employee"} if normalize_role(user_role) == "employee" else {"employee", "management"}

    if access not in accessible_access:
        return False

    chunk_document_id = normalize_document_id(chunk.metadata.get("document_id"))
    chunk_user_id = normalize_document_id(chunk.metadata.get("user_id"))
    chunk_scope = chunk.metadata.get("document_scope") or "policy"

    if scope == "my-document":
        if not document_id:
            return False
        if chunk_document_id != normalize_document_id(document_id):
            return False
        if user_id and chunk_user_id and chunk_user_id != normalize_document_id(user_id):
            return False
        return True

    if scope == "company":
        return chunk_scope == "policy"

    if document_id:
        if chunk_document_id == normalize_document_id(document_id):
            if user_id and chunk_user_id and chunk_user_id != normalize_document_id(user_id):
                return False
            return True
        return chunk_scope == "policy"

    return chunk_scope == "policy"


def keyword_score(question: str, document) -> int:
    query_terms = set(extract_terms(question))
    ranked_terms = significant_terms(question)

    if not query_terms:
        return 0

    normalized_source_name = normalize_text(document.metadata.get("source_name", ""))
    source_terms = set(normalized_source_name.split())
    page_text = normalize_text(document.page_content)
    page_terms = set(page_text.split())

    exact_source_matches = len(query_terms & source_terms)
    source_matches = sum(1 for term in query_terms if term in normalized_source_name)
    content_matches = sum(1 for term in query_terms if term in page_text)
    exact_content_matches = len(set(ranked_terms) & page_terms)
    phrase_hits = phrase_match_size(ranked_terms, page_text, gap_limit=2)
    source_phrase_hits = phrase_match_size(ranked_terms, normalized_source_name, gap_limit=1)

    score = exact_source_matches * 50 + source_matches * 20 + content_matches
    score += exact_content_matches * 12
    score += phrase_hits * 90
    score += source_phrase_hits * 45

    if ranked_terms and exact_content_matches == len(set(ranked_terms)):
        score += 120

    return score


def lexical_candidates(
    question: str,
    user_role: str,
    scope: str = "company",
    document_id: str = "",
    user_id: str = "",
):
    chunks = [
        chunk
        for chunk in get_policy_chunks()
        if matches_chunk_scope(chunk, user_role, scope, document_id, user_id)
    ]
    lexical_limit = max(TOP_K_CANDIDATES * 2, 24)

    ranked = sorted(
        ((chunk, keyword_score(question, chunk)) for chunk in chunks),
        key=lambda item: item[1],
        reverse=True,
    )

    return [chunk for chunk, score in ranked[:lexical_limit] if score > 0]


@lru_cache(maxsize=1)
def get_embeddings():
    model_name = os.getenv(
        "EMBEDDING_MODEL_NAME",
        "sentence-transformers/all-MiniLM-L6-v2",
    )

    try:
        return HuggingFaceEmbeddings(
            model_name=model_name,
            model_kwargs={"local_files_only": True},
        )
    except Exception:
        try:
            return HuggingFaceEmbeddings(model_name=model_name)
        except Exception as exc:
            raise HTTPException(
                status_code=503,
                detail=(
                    "Embedding model could not be loaded. "
                    "Check internet access or pre-download "
                    f"{model_name} before using policy search."
                ),
            ) from exc


def reset_vector_store(reason: str):
    if os.path.exists(VECTOR_DB_DIR):
        shutil.rmtree(VECTOR_DB_DIR, ignore_errors=True)
    log_event("vector_store_reset", reason=reason)


def persist_vector_db(vector_db):
    persist = getattr(vector_db, "persist", None)

    if callable(persist):
        persist()


def vector_store_needs_rebuild():
    vector_dir = Path(VECTOR_DB_DIR)

    if not vector_dir.exists():
        return True

    if not any(vector_dir.iterdir()):
        return True

    return False


def vector_store_missing_document_ids(vector_db=None):
    session = SessionLocal()

    try:
        completed_document_ids = {
            str(document_id)
            for (document_id,) in session.query(Document.id)
            .filter(Document.embedding_status == "completed", Document.chunk_count > 0)
            .all()
        }
    finally:
        session.close()

    if not completed_document_ids:
        return set()

    try:
        active_vector_db = vector_db or Chroma(
            persist_directory=VECTOR_DB_DIR,
            embedding_function=get_embeddings(),
            collection_name=VECTOR_COLLECTION_NAME,
        )
        records = active_vector_db._collection.get(include=["metadatas"])
        indexed_document_ids = {
            normalize_document_id(metadata.get("document_id"))
            for metadata in records.get("metadatas", [])
            if metadata
        }
        indexed_document_ids.discard("")
        return completed_document_ids - indexed_document_ids
    except Exception:
        logger.exception("Could not validate vector store sync against document metadata.")
        return set()


def rebuild_vector_db():
    reset_vector_store("rebuild_requested")

    chunks = list(get_policy_chunks())

    if not chunks:
        raise HTTPException(status_code=404, detail="No PDF documents found to index.")

    vector_db = Chroma.from_documents(
        chunks,
        get_embeddings(),
        persist_directory=VECTOR_DB_DIR,
        collection_name=VECTOR_COLLECTION_NAME,
    )
    persist_vector_db(vector_db)
    get_vector_db.cache_clear()
    bump_vector_cache_version()
    log_event("vector_store_rebuilt", chunk_count=len(chunks))
    return vector_db


def load_vector_db():
    global VECTOR_SYNC_VALIDATED

    if vector_store_needs_rebuild():
        return rebuild_vector_db()

    try:
        vector_db = Chroma(
            persist_directory=VECTOR_DB_DIR,
            embedding_function=get_embeddings(),
            collection_name=VECTOR_COLLECTION_NAME,
        )
        vector_db._collection.count()
        if not VECTOR_SYNC_VALIDATED:
            missing_document_ids = vector_store_missing_document_ids(vector_db)
            VECTOR_SYNC_VALIDATED = True
            if missing_document_ids:
                log_event("vector_store_out_of_sync", missing_document_ids=sorted(missing_document_ids))
                return rebuild_vector_db()
        return vector_db
    except Exception as exc:
        message = str(exc).lower()
        if "no such table" in message or "sqlite" in message:
            log_event("vector_store_corrupt", detail=str(exc))
            return rebuild_vector_db()
        raise


@lru_cache(maxsize=1)
def get_vector_db():
    with VECTOR_DB_LOCK:
        try:
            return load_vector_db()
        except Exception as exc:
            if isinstance(exc, HTTPException):
                raise
            raise HTTPException(
                status_code=503,
                detail=f"Policy search is unavailable: {exc}",
            ) from exc


def vector_collection_count(vector_db=None) -> int:
    try:
        active_vector_db = vector_db or get_vector_db()
        return int(active_vector_db._collection.count())
    except Exception:
        return 0


def is_vector_id_lookup_error(exc: Exception) -> bool:
    return "error finding id" in str(exc).lower()


def filter_vector_results(candidates, user_role: str, scope: str, document_id: str = "", user_id: str = ""):
    return [
        (document, score)
        for document, score in candidates
        if matches_chunk_scope(document, user_role, scope, document_id, user_id)
    ]


def candidate_key(document):
    return (
        normalize_document_id(document.metadata.get("document_id")),
        document.metadata.get("page"),
        document.metadata.get("source"),
        normalize_text((document.page_content or "")[:160]),
    )


def candidate_debug_payload(candidates, *, include_scores: bool = True, limit: int = RAW_VECTOR_LOG_LIMIT):
    payload = []

    for item in list(candidates)[:limit]:
        if include_scores:
            document, score = item
        else:
            document, score = item, None

        payload.append(
            {
                "score": round(float(score), 6) if score is not None else None,
                "document_id": normalize_document_id(document.metadata.get("document_id")),
                "document_name": document.metadata.get("source_name") or source_name(document.metadata.get("source")),
                "source": document.metadata.get("source"),
                "scope": document.metadata.get("document_scope"),
                "access": document.metadata.get("access"),
                "page": document.metadata.get("page"),
                "user_id": normalize_document_id(document.metadata.get("user_id")),
                "text_preview": _normalize_preview(document.page_content),
            }
        )

    return payload


def _normalize_preview(text: str, limit: int = 180) -> str:
    normalized = re.sub(r"\s+", " ", text or "").strip()
    if len(normalized) <= limit:
        return normalized
    return f"{normalized[:limit].rstrip()}..."


def merge_retrieved_documents(question: str, vector_matches, lexical_matches):
    ranked_candidates = {}

    for document, score in vector_matches:
        key = candidate_key(document)
        entry = ranked_candidates.setdefault(
            key,
            {
                "document": document,
                "vector_score": None,
                "keyword_score": 0,
            },
        )
        entry["vector_score"] = float(score) if entry["vector_score"] is None else min(entry["vector_score"], float(score))
        entry["keyword_score"] = max(entry["keyword_score"], keyword_score(question, document))

    for document in lexical_matches:
        key = candidate_key(document)
        entry = ranked_candidates.setdefault(
            key,
            {
                "document": document,
                "vector_score": None,
                "keyword_score": 0,
            },
        )
        entry["keyword_score"] = max(entry["keyword_score"], keyword_score(question, document))

    ranked = sorted(
        ranked_candidates.values(),
        key=lambda item: (
            -item["keyword_score"],
            item["vector_score"] if item["vector_score"] is not None else float("inf"),
        ),
    )

    return [item["document"] for item in ranked[:TOP_K_RESULTS]]


def unfiltered_vector_candidates(vector_db, question: str, user_role: str, scope: str, document_id: str = "", user_id: str = ""):
    collection_count = vector_collection_count(vector_db)
    candidate_limit = max(TOP_K_CANDIDATES * 4, TOP_K_RESULTS * 4)
    upper_bound = collection_count or candidate_limit
    seen = {}

    while candidate_limit <= max(upper_bound, TOP_K_RESULTS):
        raw_candidates = vector_db.similarity_search_with_score(
            question,
            k=max(candidate_limit, TOP_K_RESULTS),
        )
        filtered_candidates = filter_vector_results(
            raw_candidates,
            user_role,
            scope,
            document_id,
            user_id,
        )

        for document, score in filtered_candidates:
            candidate_key = (
                normalize_document_id(document.metadata.get("document_id")),
                document.metadata.get("page"),
                document.metadata.get("source"),
                document.page_content[:120],
            )
            existing = seen.get(candidate_key)
            if existing is None or float(score) < float(existing[1]):
                seen[candidate_key] = (document, score)

        if len(seen) >= TOP_K_RESULTS or candidate_limit >= upper_bound:
            break

        candidate_limit = min(max(candidate_limit * 2, candidate_limit + TOP_K_RESULTS), upper_bound)

    return sorted(seen.values(), key=lambda item: float(item[1]))


def query_vector_store(vector_db, question: str, *, k: int, filter_payload=None):
    if filter_payload:
        return vector_db.similarity_search_with_score(question, k=k, filter=filter_payload)

    return vector_db.similarity_search_with_score(question, k=k)


def raw_vector_candidates(question: str):
    vector_db = get_vector_db()
    return query_vector_store(vector_db, question, k=TOP_K_CANDIDATES)


def vector_candidates(question: str, user_role: str, scope: str, document_id: str = "", user_id: str = ""):
    global VECTOR_FILTERS_BROKEN
    vector_db = get_vector_db()
    active_filter = combine_filters(get_access_filter(user_role), document_filter(document_id, user_id))
    company_filter = combine_filters(get_access_filter(user_role), policy_filter())
    available_filter = all_documents_filter(user_role, user_id)
    filter_payload = available_filter

    if scope == "my-document":
        filter_payload = active_filter
    elif scope == "company":
        filter_payload = company_filter
    elif document_id:
        filter_payload = active_filter

    if filter_payload and not VECTOR_FILTERS_BROKEN:
        try:
            return query_vector_store(
                vector_db,
                question,
                k=TOP_K_CANDIDATES,
                filter_payload=filter_payload,
            )
        except Exception as exc:
            if not is_vector_id_lookup_error(exc):
                raise

            VECTOR_FILTERS_BROKEN = True
            log_event(
                "vector_filter_lookup_error",
                question=question[:200],
                scope=scope,
                document_id=document_id,
                user_id=user_id,
                collection_count=vector_collection_count(vector_db),
                detail=str(exc),
            )

    try:
        fallback_candidates = unfiltered_vector_candidates(
            vector_db,
            question,
            user_role,
            scope,
            document_id,
            user_id,
        )
        log_event(
            "vector_filter_fallback_used",
            question=question[:200],
            scope=scope,
            document_id=document_id,
            user_id=user_id,
            candidate_count=len(fallback_candidates),
            filters_broken=VECTOR_FILTERS_BROKEN,
        )
        return fallback_candidates[:TOP_K_RESULTS]
    except Exception as fallback_exc:
        log_event(
            "vector_filter_fallback_failed",
            question=question[:200],
            scope=scope,
            document_id=document_id,
            user_id=user_id,
            detail=str(fallback_exc),
        )

        try:
            repaired_vector_db = rebuild_vector_db()
            repaired_candidates = unfiltered_vector_candidates(
                repaired_vector_db,
                question,
                user_role,
                scope,
                document_id,
                user_id,
            )
            log_event(
                "vector_filter_rebuild_fallback_used",
                question=question[:200],
                scope=scope,
                document_id=document_id,
                user_id=user_id,
                candidate_count=len(repaired_candidates),
            )
            return repaired_candidates[:TOP_K_RESULTS]
        except Exception as retry_exc:
            log_event(
                "vector_filter_retry_failed",
                question=question[:200],
                scope=scope,
                document_id=document_id,
                user_id=user_id,
                collection_count=vector_collection_count(),
                detail=str(retry_exc),
            )
            return []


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
    retrieval_started = time.perf_counter()
    raw_candidates = []

    try:
        raw_candidates = raw_vector_candidates(question)
        log_event(
            "retrieval_raw_vector_results",
            question=question,
            scope=scope,
            document_id=document_id,
            user_id=user_id,
            raw_vector_count=len(raw_candidates),
            top_matches=candidate_debug_payload(raw_candidates),
        )
    except Exception as exc:
        log_event(
            "retrieval_raw_vector_failure",
            question=question,
            scope=scope,
            document_id=document_id,
            user_id=user_id,
            detail=str(exc),
        )

    candidates = vector_candidates(question, user_role, scope, document_id, user_id)
    lexical = lexical_candidates(question, user_role, scope, document_id, user_id)
    log_event(
        "retrieval_filtered_results",
        question=question,
        scope=scope,
        document_id=document_id,
        user_id=user_id,
        filtered_vector_count=len(candidates),
        top_matches=candidate_debug_payload(candidates),
    )
    final_documents = merge_retrieved_documents(question, candidates, lexical)

    final_context_length = sum(len(document.page_content or "") for document in final_documents)
    log_event(
        "retrieval_complete",
        question=question,
        scope=scope,
        document_id=document_id,
        user_id=user_id,
        raw_vector_count=len(raw_candidates),
        vector_candidates=len(candidates),
        lexical_candidates=len(lexical),
        filtered_chunks_count=len(candidates),
        final_chunks_count=len(final_documents),
        final_context_length=final_context_length,
        elapsed_ms=round((time.perf_counter() - retrieval_started) * 1000, 2),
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
            VECTOR_CACHE_VERSION,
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
            temperature=0,
            api_key=api_key,
            base_url=base_url,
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


def save_chat_history(db: Session, user_id: int, question: str, answer: str, details):
    chat = ChatHistory(
        user_id=user_id,
        question=question,
        answer=answer,
        document_name=details["document_name"],
        page_number=details["page_number"],
    )
    db.add(chat)
    db.commit()


def embedding_model_name():
    return os.getenv(
        "EMBEDDING_MODEL_NAME",
        "sentence-transformers/all-MiniLM-L6-v2",
    )
