import os
import shutil
from functools import lru_cache
from pathlib import Path

from fastapi import HTTPException
from langchain_chroma import Chroma
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_core.documents import Document as LangChainDocument

from backend.db import SessionLocal
from backend.models import Document

from . import config
from .chunking import get_policy_chunks
from .filters import matches_chunk_scope
from .logging_utils import logger, log_event
from .metadata import annotate_documents
from .normalization import candidate_sort_key, normalize_document_id, normalize_scope
from .query_processing import build_query_profile
from .ranking import merge_snapshot_documents
from .scoring import document_group_key


def _env_float(name: str, default: float) -> float:
    try:
        return float(str(os.getenv(name, default)).strip())
    except (TypeError, ValueError, AttributeError):
        return default


def _run_with_timeout(operation: str, timeout_seconds: float, callback, *args, **kwargs):
    future = config.QUERY_TIMEOUT_EXECUTOR.submit(callback, *args, **kwargs)

    try:
        return future.result(timeout=timeout_seconds)
    except Exception as exc:
        from concurrent.futures import TimeoutError as FuturesTimeoutError

        if isinstance(exc, FuturesTimeoutError):
            future.cancel()
            log_event(
                "QUERY_TIMEOUT",
                operation=operation,
                timeout_seconds=timeout_seconds,
            )
            raise TimeoutError(f"{operation} timed out after {timeout_seconds} seconds.") from exc
        raise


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


def embedding_model_name():
    return os.getenv(
        "EMBEDDING_MODEL_NAME",
        "sentence-transformers/all-MiniLM-L6-v2",
    )


def reset_vector_store(reason: str):
    if os.path.exists(config.VECTOR_DB_DIR):
        shutil.rmtree(config.VECTOR_DB_DIR, ignore_errors=True)
    log_event("vector_store_reset", reason=reason)


def persist_vector_db(vector_db):
    persist = getattr(vector_db, "persist", None)

    if callable(persist):
        persist()


def vector_store_needs_rebuild():
    vector_dir = Path(config.VECTOR_DB_DIR)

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
            persist_directory=config.VECTOR_DB_DIR,
            embedding_function=get_embeddings(),
            collection_name=config.VECTOR_COLLECTION_NAME,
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


@lru_cache(maxsize=1)
def get_active_document_ids_snapshot():
    session = SessionLocal()

    try:
        return frozenset(
            normalize_document_id(document_id)
            for (document_id,) in session.query(Document.id)
            .filter(Document.embedding_status == "completed", Document.chunk_count > 0)
            .all()
            if normalize_document_id(document_id)
        )
    finally:
        session.close()


def is_active_document_id(document_id) -> bool:
    normalized_document_id = normalize_document_id(document_id)

    if not normalized_document_id:
        return False

    return normalized_document_id in get_active_document_ids_snapshot()


def rebuild_vector_db():
    reset_vector_store("rebuild_requested")

    chunks = list(get_policy_chunks())

    if not chunks:
        raise HTTPException(status_code=404, detail="No PDF documents found to index.")

    vector_db = Chroma.from_documents(
        chunks,
        get_embeddings(),
        persist_directory=config.VECTOR_DB_DIR,
        collection_name=config.VECTOR_COLLECTION_NAME,
    )
    persist_vector_db(vector_db)
    get_vector_db.cache_clear()
    log_event("vector_store_rebuilt", chunk_count=len(chunks))
    return vector_db


def load_vector_db():
    if vector_store_needs_rebuild():
        return rebuild_vector_db()

    try:
        vector_db = Chroma(
            persist_directory=config.VECTOR_DB_DIR,
            embedding_function=get_embeddings(),
            collection_name=config.VECTOR_COLLECTION_NAME,
        )
        vector_db._collection.count()
        if not config.VECTOR_SYNC_VALIDATED:
            missing_document_ids = vector_store_missing_document_ids(vector_db)
            config.VECTOR_SYNC_VALIDATED = True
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
    with config.VECTOR_DB_LOCK:
        try:
            return load_vector_db()
        except Exception as exc:
            if isinstance(exc, HTTPException):
                raise
            raise HTTPException(
                status_code=503,
                detail=f"Policy search is unavailable: {exc}",
            ) from exc


@lru_cache(maxsize=1)
def get_retrieval_vector_db():
    if vector_store_needs_rebuild():
        raise HTTPException(
            status_code=503,
            detail="Policy search is unavailable because the vector store is not ready.",
        )

    with config.VECTOR_DB_LOCK:
        try:
            vector_db = Chroma(
                persist_directory=config.VECTOR_DB_DIR,
                embedding_function=get_embeddings(),
                collection_name=config.VECTOR_COLLECTION_NAME,
            )
            vector_db._collection.count()
            return vector_db
        except Exception as exc:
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


@lru_cache(maxsize=1)
def get_vector_documents_snapshot():
    vector_db = get_retrieval_vector_db()
    collection_count = vector_collection_count(vector_db)
    documents = []

    if collection_count <= 0:
        return tuple()

    for offset in range(0, collection_count, config.VECTOR_SNAPSHOT_PAGE_SIZE):
        try:
            records = _run_with_timeout(
                "vector_snapshot_page",
                config.VECTOR_SEARCH_TIMEOUT_SECONDS,
                vector_db._collection.get,
                include=["documents", "metadatas"],
                limit=min(config.VECTOR_SNAPSHOT_PAGE_SIZE, collection_count - offset),
                offset=offset,
            )
        except TimeoutError:
            log_event(
                "vector_snapshot_timeout",
                offset=offset,
                collection_count=collection_count,
            )
            break
        except Exception:
            logger.exception("Could not load vector snapshot page for lexical fallback.")
            break

        raw_documents = records.get("documents", []) or []
        raw_metadatas = records.get("metadatas", []) or []

        for page_content, metadata in zip(raw_documents, raw_metadatas):
            if not page_content or not metadata:
                continue

            documents.append(
                LangChainDocument(
                    page_content=page_content,
                    metadata=dict(metadata),
                )
            )

        if not raw_documents:
            break

    active_documents = [
        document
        for document in annotate_documents(documents)
        if is_active_document_id(document.metadata.get("document_id"))
    ]
    return tuple(sorted(active_documents, key=candidate_sort_key))


def is_vector_id_lookup_error(exc: Exception) -> bool:
    return "error finding id" in str(exc).lower()


def _matches_filter_condition(metadata_value, expected_value) -> bool:
    if isinstance(expected_value, dict):
        for operator, operand in expected_value.items():
            if operator == "$eq":
                if metadata_value != operand:
                    return False
                continue
            return False
        return True

    return metadata_value == expected_value


def _metadata_matches_filter(metadata: dict, filter_payload) -> bool:
    if not filter_payload:
        return True

    if not isinstance(filter_payload, dict):
        return False

    for key, value in filter_payload.items():
        if key == "$or":
            return any(_metadata_matches_filter(metadata, item) for item in value or [])

        if key == "$and":
            return all(_metadata_matches_filter(metadata, item) for item in value or [])

        if key.startswith("$"):
            return False

        if not _matches_filter_condition(metadata.get(key), value):
            return False

    return True


def _filter_similarity_results(candidates, filter_payload):
    if not filter_payload:
        return list(candidates or [])

    return [
        (document, score)
        for document, score in candidates or []
        if _metadata_matches_filter(document.metadata or {}, filter_payload)
    ]


def _search_with_metadata_filter_fallback(vector_db, question: str, *, k: int, filter_payload):
    fallback_k = max(k, config.TOP_K_CANDIDATES * 20, config.TOP_K_RESULTS * 20)
    raw_candidates = vector_db.similarity_search_with_score(question, k=fallback_k)
    return _filter_similarity_results(raw_candidates, filter_payload)[:k]


def similarity_search_with_optional_filter(vector_db, question: str, *, k: int, filter_payload=None):
    if not filter_payload:
        return vector_db.similarity_search_with_score(question, k=k)

    try:
        return vector_db.similarity_search_with_score(question, k=k, filter=filter_payload)
    except Exception as exc:
        if not is_vector_id_lookup_error(exc):
            raise

        log_event(
            "vector_filter_local_fallback",
            detail=str(exc),
            requested_k=k,
            filter_payload=filter_payload,
            filter_keys=extract_filter_keys(filter_payload),
            filter_types=extract_filter_types(filter_payload),
        )
        config.VECTOR_FILTERS_BROKEN = True
        return _search_with_metadata_filter_fallback(
            vector_db,
            question,
            k=k,
            filter_payload=filter_payload,
        )


def extract_filter_keys(filter_payload) -> list[str]:
    keys = set()

    def visit(value):
        if isinstance(value, dict):
            for key, nested in value.items():
                if isinstance(key, str) and not key.startswith("$"):
                    keys.add(key)
                visit(nested)
        elif isinstance(value, list):
            for item in value:
                visit(item)

    visit(filter_payload)
    return sorted(keys)


def extract_filter_types(filter_payload) -> dict[str, list[str]]:
    field_types = {}

    def add_type(key: str, value):
        if isinstance(value, dict):
            visit(value)
            return

        if isinstance(value, list):
            for item in value:
                visit(item)
            return

        field_types.setdefault(key, set()).add(type(value).__name__)

    def visit(value):
        if isinstance(value, dict):
            for key, nested in value.items():
                if isinstance(key, str) and not key.startswith("$"):
                    add_type(key, nested)
                else:
                    visit(nested)
        elif isinstance(value, list):
            for item in value:
                visit(item)

    visit(filter_payload)
    return {
        key: sorted(value_types)
        for key, value_types in field_types.items()
    }


@lru_cache(maxsize=1)
def get_vector_metadata_keys_snapshot():
    try:
        vector_db = get_retrieval_vector_db()
        records = _run_with_timeout(
            "vector_metadata_keys",
            config.VECTOR_SEARCH_TIMEOUT_SECONDS,
            vector_db._collection.get,
            include=["metadatas"],
            limit=25,
        )
    except Exception:
        return tuple()

    keys = {
        str(key)
        for metadata in records.get("metadatas", []) or []
        if metadata
        for key in metadata.keys()
    }
    return tuple(sorted(keys))


@lru_cache(maxsize=1)
def get_vector_metadata_types_snapshot():
    try:
        vector_db = get_retrieval_vector_db()
        records = _run_with_timeout(
            "vector_metadata_types",
            config.VECTOR_SEARCH_TIMEOUT_SECONDS,
            vector_db._collection.get,
            include=["metadatas"],
            limit=100,
        )
    except Exception:
        return {}

    field_types = {}
    for metadata in records.get("metadatas", []) or []:
        if not metadata:
            continue
        for key, value in metadata.items():
            field_types.setdefault(str(key), set()).add(type(value).__name__)

    return {
        key: sorted(value_types)
        for key, value_types in field_types.items()
    }


def accessible_snapshot_documents(
    user_role: str,
    scope: str,
    document_id: str = "",
    user_id: str = "",
):
    return [
        chunk
        for chunk in get_vector_documents_snapshot()
        if matches_chunk_scope(chunk, user_role, scope, document_id, user_id)
    ]


def safe_default_documents(
    user_role: str,
    scope: str,
    document_id: str = "",
    user_id: str = "",
):
    accessible_documents = accessible_snapshot_documents(
        user_role,
        scope,
        document_id,
        user_id,
    )
    deduped_accessible_documents = merge_snapshot_documents(accessible_documents)

    if deduped_accessible_documents:
        grouped_documents = {}
        for document in deduped_accessible_documents:
            grouped_documents.setdefault(document_group_key(document), []).append(document)

        selected_documents = []
        for group in grouped_documents.values():
            selected_documents.extend(group[:1])
            if len(selected_documents) >= config.TOP_K_RESULTS:
                break

        return selected_documents[:config.TOP_K_RESULTS]

    return merge_snapshot_documents(list(get_vector_documents_snapshot()))[:config.TOP_K_RESULTS]


def filter_vector_results(candidates, user_role: str, scope: str, document_id: str = "", user_id: str = ""):
    return [
        (document, score)
        for document, score in candidates
        if is_active_document_id(document.metadata.get("document_id"))
        and matches_chunk_scope(document, user_role, scope, document_id, user_id)
    ]
