import os
import shutil
import time
from functools import lru_cache
from pathlib import Path

from fastapi import HTTPException
from langchain_chroma import Chroma
from langchain_community.embeddings import HuggingFaceEmbeddings

from backend.services.document_runtime_cache import get_active_document_ids_cache

from . import config
from .chunking import get_policy_chunks
from .logging_utils import log_event, log_pipeline_trace
from .normalization import normalize_document_id
from .vector_adapter import get_vector_store_adapter

_VECTOR_INFO_CACHE = {"expires_at": 0.0, "value": None}


def invalidate_vector_info_cache():
    _VECTOR_INFO_CACHE["value"] = None
    _VECTOR_INFO_CACHE["expires_at"] = 0.0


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
            log_event("QUERY_TIMEOUT", operation=operation, timeout_seconds=timeout_seconds)
            raise TimeoutError(f"{operation} timed out after {timeout_seconds} seconds.") from exc
        raise


def _timed_similarity_search_with_score(vector_db, question: str, *, k: int, filter_payload=None):
    if vector_db is None:
        log_event(
            "VECTOR_DB_CALLED",
            query=question[:200],
            requested_k=k,
            filtered=bool(filter_payload),
            status="missing_vector_db",
        )
        raise RuntimeError("Vector search not executed")

    vector_adapter = get_vector_store_adapter(vector_db)
    embedding_function = getattr(vector_db, "_embedding_function", None)
    collection = getattr(vector_db, "_collection", None)

    if embedding_function is None or collection is None or not hasattr(embedding_function, "embed_query"):
        log_event(
            "VECTOR_DB_CALLED",
            query=question[:200],
            requested_k=k,
            filtered=bool(filter_payload),
            mode="adapter-fallback",
        )
        log_event("EMBEDDING_STARTED", query=question[:200], filtered=bool(filter_payload), mode="adapter-fallback")
        log_event("VECTOR_SEARCH_STARTED", query=question[:200], requested_k=k, filtered=bool(filter_payload), mode="adapter-fallback")
        chroma_started = time.perf_counter()
        results = vector_adapter.similarity_search_with_score(question, k=k, filter_payload=filter_payload)
        log_event(
            "CHROMA_QUERY_TIME",
            elapsed_ms=round((time.perf_counter() - chroma_started) * 1000, 2),
            requested_k=k,
            filtered=bool(filter_payload),
            fallback_driver="langchain-wrapper",
        )
        log_pipeline_trace(
            stage="vector_query",
            input_count=1,
            output_count=len(results or []),
            filtered=bool(filter_payload),
            requested_k=k,
            mode="adapter-fallback",
        )
        if results is None:
            raise RuntimeError("Vector search not executed")
        return results

    log_event(
        "VECTOR_DB_CALLED",
        query=question[:200],
        requested_k=k,
        filtered=bool(filter_payload),
    )
    log_event("EMBEDDING_STARTED", query=question[:200], filtered=bool(filter_payload))
    embed_started = time.perf_counter()
    query_embedding = embedding_function.embed_query(question)
    embed_elapsed_ms = round((time.perf_counter() - embed_started) * 1000, 2)
    log_event("EMBED_TIME", elapsed_ms=embed_elapsed_ms, query=question[:200])
    log_pipeline_trace(
        stage="embedding",
        input_count=1,
        output_count=1 if query_embedding is not None else 0,
        filtered=bool(filter_payload),
    )

    log_event("VECTOR_SEARCH_STARTED", query=question[:200], requested_k=k, filtered=bool(filter_payload))
    chroma_started = time.perf_counter()
    results = vector_adapter.query_embeddings(query_embedding, k=k, filter_payload=filter_payload)
    log_event(
        "CHROMA_QUERY_TIME",
        elapsed_ms=round((time.perf_counter() - chroma_started) * 1000, 2),
        requested_k=k,
        filtered=bool(filter_payload),
        result_count=len(results or []),
    )
    log_pipeline_trace(
        stage="vector_query",
        input_count=1,
        output_count=len(results or []),
        filtered=bool(filter_payload),
        requested_k=k,
    )
    if results is None:
        raise RuntimeError("Vector search not executed")
    return results


@lru_cache(maxsize=1)
def get_embeddings():
    model_name = os.getenv("EMBEDDING_MODEL_NAME", "sentence-transformers/all-MiniLM-L6-v2")
    try:
        return HuggingFaceEmbeddings(model_name=model_name, model_kwargs={"local_files_only": True})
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
    return os.getenv("EMBEDDING_MODEL_NAME", "sentence-transformers/all-MiniLM-L6-v2")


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


def vector_store_indexed_document_ids(vector_db=None) -> set[str]:
    try:
        active_vector_db = vector_db or Chroma(
            persist_directory=config.VECTOR_DB_DIR,
            embedding_function=get_embeddings(),
            collection_name=config.VECTOR_COLLECTION_NAME,
        )
        records = active_vector_db._collection.get(include=["metadatas"])
    except Exception:
        return set()

    indexed_document_ids = {
        normalize_document_id(metadata.get("document_id"))
        for metadata in records.get("metadatas", []) or []
        if metadata
    }
    indexed_document_ids.discard("")
    return indexed_document_ids


def vector_store_document_entry_counts(vector_db=None) -> dict[str, int]:
    try:
        active_vector_db = vector_db or Chroma(
            persist_directory=config.VECTOR_DB_DIR,
            embedding_function=get_embeddings(),
            collection_name=config.VECTOR_COLLECTION_NAME,
        )
        records = active_vector_db._collection.get(include=["metadatas"])
    except Exception:
        return {}

    counts = {}
    for metadata in records.get("metadatas", []) or []:
        document_id = normalize_document_id((metadata or {}).get("document_id"))
        if not document_id:
            continue
        counts[document_id] = counts.get(document_id, 0) + 1
    return counts


def vector_store_missing_document_ids(vector_db=None):
    completed_document_ids = set(get_active_document_ids_cache())
    if not completed_document_ids:
        return set()
    try:
        indexed_document_ids = vector_store_indexed_document_ids(vector_db)
        return completed_document_ids - indexed_document_ids
    except Exception:
        return set()


@lru_cache(maxsize=1)
def get_active_document_ids_snapshot():
    return frozenset(get_active_document_ids_cache())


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
        ids=[str(chunk.metadata.get("chunk_id") or "") for chunk in chunks],
        persist_directory=config.VECTOR_DB_DIR,
        collection_name=config.VECTOR_COLLECTION_NAME,
    )
    persist_vector_db(vector_db)
    invalidate_vector_info_cache()
    get_vector_db.cache_clear()
    get_retrieval_vector_db.cache_clear()
    from .vector_snapshots import (
        get_vector_documents_snapshot,
        get_vector_hierarchy_index,
        get_vector_metadata_keys_snapshot,
        get_vector_metadata_types_snapshot,
    )

    get_vector_documents_snapshot.cache_clear()
    get_active_document_ids_snapshot.cache_clear()
    get_vector_metadata_keys_snapshot.cache_clear()
    get_vector_metadata_types_snapshot.cache_clear()
    get_vector_hierarchy_index.cache_clear()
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
            raise HTTPException(status_code=503, detail=f"Policy search is unavailable: {exc}") from exc


@lru_cache(maxsize=1)
def get_retrieval_vector_db():
    if vector_store_needs_rebuild():
        raise HTTPException(status_code=503, detail="Policy search is unavailable because the vector store is not ready.")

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
            raise HTTPException(status_code=503, detail=f"Policy search is unavailable: {exc}") from exc


def vector_collection_count(vector_db=None) -> int:
    now = time.time()
    cached_value = _VECTOR_INFO_CACHE.get("value")
    if vector_db is None and cached_value is not None and float(_VECTOR_INFO_CACHE.get("expires_at") or 0.0) > now:
        return int(cached_value)

    try:
        active_vector_db = vector_db or get_vector_db()
        collection_count = int(get_vector_store_adapter(active_vector_db).count())
        if vector_db is None:
            _VECTOR_INFO_CACHE["value"] = collection_count
            _VECTOR_INFO_CACHE["expires_at"] = now + float(config.VECTOR_INFO_CACHE_TTL_SECONDS)
        return collection_count
    except Exception:
        return int(cached_value or 0)
