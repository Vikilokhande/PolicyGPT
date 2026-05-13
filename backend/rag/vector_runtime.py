import os
import shutil
import threading
import time
from functools import lru_cache
from pathlib import Path

from fastapi import HTTPException
from qdrant_client import QdrantClient
from qdrant_client.models import VectorParams, Distance
try:
    from langchain_huggingface import HuggingFaceEmbeddings
except ImportError:  # pragma: no cover - safe fallback during dependency rollout
    from langchain_community.embeddings import HuggingFaceEmbeddings

from backend.services.document_runtime_cache import get_active_document_ids_cache

from . import config
from .chunking import get_policy_chunks
from .logging_utils import log_event, log_pipeline_trace
from .normalization import normalize_document_id
from .vector_adapter import get_vector_store_adapter

_VECTOR_INFO_CACHE = {"expires_at": 0.0, "value": None}
_EMBEDDINGS_LOCK = threading.RLock()
_EMBEDDINGS_INSTANCE = None

# ── TTL-based Qdrant client pool ────────────────────────────────────────────
# We deliberately do NOT use @lru_cache on QdrantClient objects.
# A dead client (WinError 10054 etc.) would be cached forever by lru_cache,
# causing every subsequent call to fail.  Instead we keep a dict with a TTL
# and re-create the client on expiry or connection error.
_CLIENT_POOL: dict[str, dict] = {}  # key → {"client": ..., "expires_at": ...}
_CLIENT_POOL_LOCK = threading.RLock()
_CLIENT_TTL_S: float = float(os.getenv("QDRANT_CLIENT_TTL_S", "30"))


def _get_pooled_client(key: str) -> QdrantClient:
    """Return a live QdrantClient, recreating it if TTL has expired."""
    now = time.monotonic()
    with _CLIENT_POOL_LOCK:
        entry = _CLIENT_POOL.get(key)
        if entry is not None and entry["expires_at"] > now:
            return entry["client"]
        client = QdrantClient(
            url=os.getenv("QDRANT_URL"),
            api_key=os.getenv("QDRANT_API_KEY"),
            timeout=30,
        )
        _CLIENT_POOL[key] = {"client": client, "expires_at": now + _CLIENT_TTL_S}
        return client


def _invalidate_pooled_client(key: str) -> None:
    with _CLIENT_POOL_LOCK:
        _CLIENT_POOL.pop(key, None)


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


def _timed_similarity_search_with_score(vector_db, question: str, *, k: int, filter_payload=None, allow_unfiltered: bool = False):
    if vector_db is None:
        log_event(
            "VECTOR_DB_CALLED",
            query=question[:200],
            requested_k=k,
            filtered=bool(filter_payload),
            status="missing_vector_db",
        )
        raise RuntimeError("Vector search not executed")

    # FIX: get_vector_store_adapter() takes 0 args — it creates its own Qdrant client.
    # Passing vector_db was a Chroma-era artifact (TypeError crash on every search).
    vector_adapter = get_vector_store_adapter()


    log_event(
        "VECTOR_DB_CALLED",
        query=question[:200],
        requested_k=k,
        filtered=bool(filter_payload),
        mode="adapter-only",
    )
    log_event("EMBEDDING_STARTED", query=question[:200], filtered=bool(filter_payload), mode="adapter-only")
    log_event("VECTOR_SEARCH_STARTED", query=question[:200], requested_k=k, filtered=bool(filter_payload), mode="adapter-only")
    
    qdrant_started = time.perf_counter()
    results = vector_adapter.similarity_search_with_score(
        question,
        k=k,
        filter_payload=filter_payload,
        allow_unfiltered=allow_unfiltered,
    )
    
    log_event(
        "QDRANT_QUERY_TIME",
        elapsed_ms=round((time.perf_counter() - qdrant_started) * 1000, 2),
        requested_k=k,
        filtered=bool(filter_payload),
        fallback_driver="adapter",
    )
    log_pipeline_trace(
        stage="vector_query",
        input_count=1,
        output_count=len(results or []),
        filtered=bool(filter_payload),
        requested_k=k,
        mode="adapter-only",
    )
    if results is None:
        raise RuntimeError("Vector search not executed")
    return results


def get_embeddings():
    global _EMBEDDINGS_INSTANCE
    if _EMBEDDINGS_INSTANCE is not None:
        return _EMBEDDINGS_INSTANCE

    model_name = os.getenv("EMBEDDING_MODEL_NAME", "sentence-transformers/all-MiniLM-L6-v2")
    with _EMBEDDINGS_LOCK:
        if _EMBEDDINGS_INSTANCE is not None:
            return _EMBEDDINGS_INSTANCE
        try:
            _EMBEDDINGS_INSTANCE = HuggingFaceEmbeddings(
                model_name=model_name,
                model_kwargs={"local_files_only": True},
            )
        except Exception:
            try:
                _EMBEDDINGS_INSTANCE = HuggingFaceEmbeddings(model_name=model_name)
            except Exception as exc:
                raise HTTPException(
                    status_code=503,
                    detail=(
                        "Embedding model could not be loaded. "
                        "Check internet access or pre-download "
                        f"{model_name} before using policy search."
                    ),
                ) from exc
        return _EMBEDDINGS_INSTANCE


def embedding_model_name():
    return os.getenv("EMBEDDING_MODEL_NAME", "sentence-transformers/all-MiniLM-L6-v2")


def reset_vector_store(reason: str):
    if os.path.exists(config.VECTOR_DB_DIR):
        shutil.rmtree(config.VECTOR_DB_DIR, ignore_errors=True)
    try:
        from qdrant_client import QdrantClient
        client = QdrantClient(
            url=os.getenv("QDRANT_URL"),
            api_key=os.getenv("QDRANT_API_KEY"),
            timeout=10
        )
        collection_name = os.getenv("QDRANT_COLLECTION_NAME", config.VECTOR_COLLECTION_NAME)
        if client.collection_exists(collection_name):
            client.delete_collection(collection_name=collection_name)
    except Exception:
        pass
    log_event("vector_store_reset", reason=reason)


def persist_vector_db(vector_db):
    """No-op for QdrantClient Cloud — Cloud storage is always persistent."""
    pass


def vector_store_needs_rebuild():
    try:
        from qdrant_client import QdrantClient
        client = QdrantClient(
            url=os.getenv("QDRANT_URL"),
            api_key=os.getenv("QDRANT_API_KEY"),
            timeout=10
        )
        collection_name = os.getenv("QDRANT_COLLECTION_NAME", config.VECTOR_COLLECTION_NAME)
        if not client.collection_exists(collection_name):
            return True
            
        count_info = client.count(collection_name=collection_name)
        if hasattr(count_info, 'count') and getattr(count_info, 'count') == 0:
            return True
        if isinstance(count_info, int) and count_info == 0:
            return True
            
        return False
    except Exception:
        return True



def vector_store_indexed_document_ids(vector_db=None) -> set[str]:
    try:
        active_vector_db = vector_db or get_retrieval_vector_db()
        offset = None
        records = {"metadatas": []}
        while True:
            points, next_offset = active_vector_db.scroll(
                collection_name=config.VECTOR_COLLECTION_NAME,
                limit=1000,
                offset=offset,
                with_payload=True,
                with_vectors=False,
            )
            records["metadatas"].extend((point.payload or {}) for point in (points or []))
            if not points or next_offset is None or next_offset == offset:
                break
            offset = next_offset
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
        active_vector_db = vector_db or get_retrieval_vector_db()
        offset = None
        records = {"metadatas": []}
        while True:
            points, next_offset = active_vector_db.scroll(
                collection_name=config.VECTOR_COLLECTION_NAME,
                limit=1000,
                offset=offset,
                with_payload=True,
                with_vectors=False,
            )
            records["metadatas"].extend((point.payload or {}) for point in (points or []))
            if not points or next_offset is None or next_offset == offset:
                break
            offset = next_offset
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

    client = QdrantClient(
        url=os.getenv("QDRANT_URL"),
        api_key=os.getenv("QDRANT_API_KEY"),
        timeout=30
    )
    collection_name = os.getenv("QDRANT_COLLECTION_NAME", config.VECTOR_COLLECTION_NAME)
    vector_size = int(os.getenv("QDRANT_VECTOR_SIZE", "384"))

    if not client.collection_exists(collection_name):
        client.create_collection(
            collection_name=collection_name,
            vectors_config=VectorParams(size=vector_size, distance=Distance.COSINE)
        )
        
    vector_db = client
    adapter = get_vector_store_adapter()
    adapter.add_documents(chunks, ids=[str(chunk.metadata.get("chunk_id") or "") for chunk in chunks])
    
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
    from .bm25_index import rebuild_bm25_index

    rebuild_bm25_index(reason="vector_store_rebuild")
    log_event("vector_store_rebuilt", chunk_count=len(chunks))
    return vector_db


def load_vector_db():
    try:
        vector_db = QdrantClient(
            url=os.getenv("QDRANT_URL"),
            api_key=os.getenv("QDRANT_API_KEY"),
            timeout=30
        )
        collection_name = os.getenv("QDRANT_COLLECTION_NAME", config.VECTOR_COLLECTION_NAME)
        if not vector_db.collection_exists(collection_name):
            log_event("vector_store_missing", detail="Qdrant collection missing, creating fresh")
            # Create the collection without wiping existing data
            vector_size = int(os.getenv("QDRANT_VECTOR_SIZE", "384"))
            vector_db.create_collection(
                collection_name=collection_name,
                vectors_config=VectorParams(size=vector_size, distance=Distance.COSINE)
            )
        # Check if we have data
        count_result = vector_db.count(collection_name=collection_name)
        count = count_result.count if hasattr(count_result, 'count') else int(count_result)
        if count == 0:
            log_event("vector_store_empty", detail="Collection is empty")
        if not config.VECTOR_SYNC_VALIDATED:
            config.VECTOR_SYNC_VALIDATED = True
            try:
                missing_document_ids = vector_store_missing_document_ids(vector_db)
                if missing_document_ids:
                    # Log missing docs but DON'T wipe the collection — trigger incremental reindex instead
                    log_event("vector_store_out_of_sync", missing_document_ids=sorted(missing_document_ids), strategy="incremental")
            except Exception as sync_exc:
                log_event("vector_sync_check_failed", detail=str(sync_exc))
        return vector_db
    except Exception as exc:
        message = str(exc).lower()
        if "not found" in message or "exist" in message:
            log_event("vector_store_corrupt", detail=str(exc))
            return rebuild_vector_db()
        raise


def get_vector_db():
    """Return a live Qdrant client (TTL-based, not lru_cache)."""
    with config.VECTOR_DB_LOCK:
        try:
            return _get_pooled_client("write")
        except Exception as exc:
            if isinstance(exc, HTTPException):
                raise
            raise HTTPException(status_code=503, detail=f"Policy search is unavailable: {exc}") from exc


def get_retrieval_vector_db():
    """Return a live Qdrant client for retrieval (TTL-based, not lru_cache)."""
    with config.VECTOR_DB_LOCK:
        try:
            return _get_pooled_client("read")
        except HTTPException:
            raise
        except Exception as exc:
            raise HTTPException(status_code=503, detail=f"Policy search is unavailable: {exc}") from exc


def vector_collection_count(vector_db=None) -> int:
    now = time.time()
    cached_value = _VECTOR_INFO_CACHE.get("value")
    if vector_db is None and cached_value is not None and float(_VECTOR_INFO_CACHE.get("expires_at") or 0.0) > now:
        return int(cached_value)

    try:
        active_vector_db = vector_db or get_vector_db()
        count_result = active_vector_db.count(
            collection_name=config.VECTOR_COLLECTION_NAME,
            exact=True,
        )
        collection_count = int(count_result.count if hasattr(count_result, "count") else count_result)
        if vector_db is None:
            _VECTOR_INFO_CACHE["value"] = collection_count
            _VECTOR_INFO_CACHE["expires_at"] = now + float(config.VECTOR_INFO_CACHE_TTL_SECONDS)
        return collection_count
    except Exception:
        return int(cached_value or 0)
