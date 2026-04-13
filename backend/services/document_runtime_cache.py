import time
from dataclasses import dataclass
from threading import RLock

from backend.db import SessionLocal
from backend.models import Document
from backend.services.document_status import DOCUMENT_STATUS_ACTIVE, normalize_document_status

_CACHE_LOCK = RLock()
_DOCUMENT_CACHE = {"loaded": False, "dirty": False, "loaded_at": 0.0, "value": None}
ACTIVE_DOCUMENTS_CACHE = {}


@dataclass(frozen=True)
class CachedDocumentRecord:
    id: int
    filename: str
    original_filename: str
    url: str
    storage_backend: str
    local_source_path: str
    uploaded_by: int | None
    document_type: str
    file_size: int
    embedding_status: str
    chunk_count: int
    embedding_model: str
    vector_collection: str
    upload_date: object
    last_processed: object
    metadata_exists: bool
    embedding_exists: bool
    retrievable: bool


@dataclass(frozen=True)
class ActiveDocumentRecord:
    document_id: str
    status: str
    embedding_exists: bool
    metadata_exists: bool
    filename: str
    original_filename: str
    source_url: str
    local_source_path: str
    uploaded_by: int | None
    document_type: str
    chunk_count: int
    vector_collection: str


def _to_cached_record(document: Document) -> CachedDocumentRecord:
    normalized_status = normalize_document_status(document.embedding_status)
    chunk_count = int(document.chunk_count or 0)
    metadata_exists = document.id is not None
    embedding_exists = normalized_status == DOCUMENT_STATUS_ACTIVE and chunk_count > 0
    retrievable = metadata_exists and embedding_exists

    return CachedDocumentRecord(
        id=int(document.id),
        filename=str(document.filename or ""),
        original_filename=str(document.original_filename or document.filename or ""),
        url=str(document.url or ""),
        storage_backend=str(document.storage_backend or ""),
        local_source_path=str(document.local_source_path or ""),
        uploaded_by=document.uploaded_by,
        document_type=str(document.document_type or "policy"),
        file_size=int(document.file_size or 0),
        embedding_status=normalized_status,
        chunk_count=chunk_count,
        embedding_model=str(document.embedding_model or ""),
        vector_collection=str(document.vector_collection or ""),
        upload_date=document.upload_date,
        last_processed=document.last_processed,
        metadata_exists=metadata_exists,
        embedding_exists=embedding_exists,
        retrievable=retrievable,
    )


def _to_active_record(cached_record: CachedDocumentRecord) -> ActiveDocumentRecord:
    return ActiveDocumentRecord(
        document_id=str(cached_record.id),
        status=cached_record.embedding_status,
        embedding_exists=cached_record.embedding_exists,
        metadata_exists=cached_record.metadata_exists,
        filename=cached_record.filename,
        original_filename=cached_record.original_filename,
        source_url=cached_record.url,
        local_source_path=cached_record.local_source_path,
        uploaded_by=cached_record.uploaded_by,
        document_type=cached_record.document_type,
        chunk_count=cached_record.chunk_count,
        vector_collection=cached_record.vector_collection,
    )


def _load_document_cache_snapshot():
    with SessionLocal() as session:
        documents = session.query(Document).all()

    by_id = {}
    by_filename = {}
    by_original_filename = {}
    active_ids = set()
    active_documents = {}
    status_map = {}

    for document in documents:
        cached_record = _to_cached_record(document)
        document_id = str(cached_record.id)
        by_id[document_id] = cached_record
        status_map[document_id] = cached_record.embedding_status

        if cached_record.filename:
            by_filename[cached_record.filename] = cached_record
        if cached_record.original_filename:
            by_original_filename[cached_record.original_filename] = cached_record

        if cached_record.retrievable:
            active_ids.add(document_id)
            active_documents[document_id] = _to_active_record(cached_record)

    return {
        "by_id": by_id,
        "by_filename": by_filename,
        "by_original_filename": by_original_filename,
        "active_ids": frozenset(active_ids),
        "active_documents": active_documents,
        "status_map": status_map,
        "loaded_at": time.time(),
    }


def refresh_document_runtime_cache():
    snapshot = _load_document_cache_snapshot()

    with _CACHE_LOCK:
        _DOCUMENT_CACHE["loaded"] = True
        _DOCUMENT_CACHE["dirty"] = False
        _DOCUMENT_CACHE["loaded_at"] = float(snapshot.get("loaded_at") or time.time())
        _DOCUMENT_CACHE["value"] = snapshot
        ACTIVE_DOCUMENTS_CACHE.clear()
        ACTIVE_DOCUMENTS_CACHE.update(snapshot["active_documents"])

    return snapshot


def get_document_cache_snapshot(*, force_refresh: bool = False):
    with _CACHE_LOCK:
        current_value = _DOCUMENT_CACHE.get("value")
        loaded = bool(_DOCUMENT_CACHE.get("loaded"))
        dirty = bool(_DOCUMENT_CACHE.get("dirty"))

    if force_refresh or dirty or not loaded or current_value is None:
        return refresh_document_runtime_cache()

    return current_value


def invalidate_document_runtime_cache():
    with _CACHE_LOCK:
        _DOCUMENT_CACHE["dirty"] = True


def get_active_documents_cache(*, force_refresh: bool = False):
    snapshot = get_document_cache_snapshot(force_refresh=force_refresh)
    return dict(snapshot["active_documents"])


def get_active_document_ids_cache(*, force_refresh: bool = False):
    return get_document_cache_snapshot(force_refresh=force_refresh)["active_ids"]


def get_document_status_map_cache(*, force_refresh: bool = False):
    return dict(get_document_cache_snapshot(force_refresh=force_refresh)["status_map"])


def get_cached_document_by_id(document_id, *, force_refresh: bool = False):
    normalized_id = str(document_id or "").strip()
    if not normalized_id:
        return None

    return get_document_cache_snapshot(force_refresh=force_refresh)["by_id"].get(normalized_id)


def get_cached_document_by_filename(filename: str, *, force_refresh: bool = False):
    normalized_filename = str(filename or "").strip()
    if not normalized_filename:
        return None

    return get_document_cache_snapshot(force_refresh=force_refresh)["by_filename"].get(normalized_filename)


def get_cached_document_by_original_filename(original_filename: str, *, force_refresh: bool = False):
    normalized_filename = str(original_filename or "").strip()
    if not normalized_filename:
        return None

    return get_document_cache_snapshot(force_refresh=force_refresh)["by_original_filename"].get(normalized_filename)


def get_cached_documents_by_ids(document_ids, *, force_refresh: bool = False):
    by_id = get_document_cache_snapshot(force_refresh=force_refresh)["by_id"]
    return {
        normalized_id: by_id[normalized_id]
        for normalized_id in {
            str(document_id or "").strip()
            for document_id in (document_ids or [])
            if str(document_id or "").strip()
        }
        if normalized_id in by_id
    }
