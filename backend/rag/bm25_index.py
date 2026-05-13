from __future__ import annotations

import json
import time
from pathlib import Path
from threading import Condition, RLock

from langchain_core.documents import Document as LangChainDocument

from . import config
from .filters import matches_chunk_scope
from .logging_utils import log_event, logger
from .metadata import annotate_documents
from .normalization import candidate_sort_key, normalize_document_id

_BM25_SCHEMA_VERSION = 1
_STATE_LOCK = RLock()
_STATE_CONDITION = Condition(_STATE_LOCK)
_STATE = {
    "documents": tuple(),
    "loaded": False,
    "rebuilding": False,
    "last_error": "",
    "last_loaded_at": 0.0,
    "last_persisted_at": 0.0,
}


def _json_safe(value):
    if isinstance(value, dict):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    if isinstance(value, set):
        return sorted(_json_safe(item) for item in value)
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    return str(value)


def _clone_document(document) -> LangChainDocument:
    return LangChainDocument(
        page_content=str(getattr(document, "page_content", "") or ""),
        metadata=dict(getattr(document, "metadata", {}) or {}),
    )


def _normalize_documents(documents) -> tuple[LangChainDocument, ...]:
    cloned_documents = [
        _clone_document(document)
        for document in list(documents or [])
        if document is not None and str(getattr(document, "page_content", "") or "").strip()
    ]
    annotate_documents(cloned_documents)
    return tuple(sorted(cloned_documents, key=candidate_sort_key))


def _document_payload(document) -> dict[str, object]:
    return {
        "page_content": str(getattr(document, "page_content", "") or ""),
        "metadata": _json_safe(dict(getattr(document, "metadata", {}) or {})),
    }


def _persist_documents(documents) -> None:
    index_path = Path(config.BM25_INDEX_PATH)
    index_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "schema_version": _BM25_SCHEMA_VERSION,
        "saved_at": round(time.time(), 6),
        "documents": [_document_payload(document) for document in list(documents or [])],
    }
    temp_path = index_path.with_suffix(f"{index_path.suffix}.tmp")
    temp_path.write_text(json.dumps(payload, ensure_ascii=True), encoding="utf-8")
    temp_path.replace(index_path)


def _load_documents_from_disk() -> tuple[LangChainDocument, ...]:
    index_path = Path(config.BM25_INDEX_PATH)
    if not index_path.exists():
        return tuple()

    payload = json.loads(index_path.read_text(encoding="utf-8"))
    records = payload.get("documents") or ()
    loaded_documents = [
        LangChainDocument(
            page_content=str((record or {}).get("page_content") or ""),
            metadata=dict((record or {}).get("metadata") or {}),
        )
        for record in records
        if record
    ]
    return _normalize_documents(loaded_documents)


def _set_documents(documents, *, loaded: bool, persisted: bool = False) -> tuple[LangChainDocument, ...]:
    normalized_documents = _normalize_documents(documents)
    now = time.time()
    with _STATE_LOCK:
        _STATE["documents"] = normalized_documents
        _STATE["loaded"] = bool(loaded)
        _STATE["last_error"] = ""
        _STATE["last_loaded_at"] = now
        if persisted:
            _STATE["last_persisted_at"] = now
    return normalized_documents


def _wait_for_rebuild_locked(timeout_seconds: float | None = None) -> tuple[LangChainDocument, ...]:
    timeout_seconds = float(timeout_seconds or config.BM25_REBUILD_WAIT_SECONDS)
    deadline = time.monotonic() + timeout_seconds
    while bool(_STATE["rebuilding"]):
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            break
        _STATE_CONDITION.wait(timeout=remaining)
    return tuple(_STATE["documents"])


def bm25_index_doc_count() -> int:
    with _STATE_LOCK:
        return len(tuple(_STATE["documents"]))


def bm25_index_ready() -> bool:
    with _STATE_LOCK:
        return bool(_STATE["loaded"])


def bm25_index_status() -> dict[str, object]:
    with _STATE_LOCK:
        return {
            "bm25_doc_count": len(tuple(_STATE["documents"])),
            "loaded": bool(_STATE["loaded"]),
            "rebuilding": bool(_STATE["rebuilding"]),
            "last_error": str(_STATE["last_error"] or ""),
            "last_loaded_at": float(_STATE["last_loaded_at"] or 0.0),
            "last_persisted_at": float(_STATE["last_persisted_at"] or 0.0),
            "path": str(config.BM25_INDEX_PATH),
        }


def ensure_bm25_index_loaded(*, reason: str = "runtime") -> tuple[LangChainDocument, ...]:
    with _STATE_LOCK:
        if bool(_STATE["loaded"]):
            return tuple(_STATE["documents"])
        if bool(_STATE["rebuilding"]):
            return _wait_for_rebuild_locked()
        _STATE["rebuilding"] = True

    try:
        documents = _load_documents_from_disk()
        source = "disk"
        if not documents:
            from .vector_snapshots import get_vector_documents_snapshot

            documents = _normalize_documents(get_vector_documents_snapshot())
            _persist_documents(documents)
            source = "snapshot_rebuild"
        _set_documents(documents, loaded=True, persisted=True)
        log_event(
            "BM25_INDEX_LOADED",
            reason=reason,
            source=source,
            bm25_doc_count=len(documents),
            bm25_index_path=str(config.BM25_INDEX_PATH),
        )
        return tuple(documents)
    except Exception as exc:
        with _STATE_LOCK:
            _STATE["last_error"] = str(exc)
        logger.warning("BM25 index load failed (%s): %s", reason, exc, exc_info=True)
        raise
    finally:
        with _STATE_LOCK:
            _STATE["rebuilding"] = False
            _STATE_CONDITION.notify_all()


def rebuild_bm25_index(*, reason: str = "manual", source_documents=None) -> tuple[LangChainDocument, ...]:
    with _STATE_LOCK:
        if bool(_STATE["rebuilding"]):
            return _wait_for_rebuild_locked()
        _STATE["rebuilding"] = True

    try:
        if source_documents is None:
            from .vector_snapshots import get_vector_documents_snapshot

            source_documents = get_vector_documents_snapshot()
        documents = _normalize_documents(source_documents)
        _persist_documents(documents)
        _set_documents(documents, loaded=True, persisted=True)
        log_event(
            "BM25_INDEX_REBUILT",
            reason=reason,
            bm25_doc_count=len(documents),
            bm25_index_path=str(config.BM25_INDEX_PATH),
        )
        return tuple(documents)
    except Exception as exc:
        with _STATE_LOCK:
            _STATE["last_error"] = str(exc)
        logger.warning("BM25 index rebuild failed (%s): %s", reason, exc, exc_info=True)
        raise
    finally:
        with _STATE_LOCK:
            _STATE["rebuilding"] = False
            _STATE_CONDITION.notify_all()


def replace_document_chunks(document_id: str, chunks) -> tuple[LangChainDocument, ...]:
    normalized_document_id = normalize_document_id(document_id)
    if not bm25_index_ready():
        ensure_bm25_index_loaded(reason="document_upsert")
    updated_chunks = _normalize_documents(chunks)
    with _STATE_LOCK:
        if bool(_STATE["rebuilding"]):
            _wait_for_rebuild_locked()
        existing_documents = [
            document
            for document in tuple(_STATE["documents"])
            if normalize_document_id((getattr(document, "metadata", {}) or {}).get("document_id")) != normalized_document_id
        ]
        merged_documents = tuple(sorted([*existing_documents, *updated_chunks], key=candidate_sort_key))
        _STATE["documents"] = merged_documents
        _STATE["loaded"] = True
        _STATE["last_error"] = ""
        _STATE["last_loaded_at"] = time.time()
    _persist_documents(merged_documents)
    with _STATE_LOCK:
        _STATE["last_persisted_at"] = time.time()
    log_event(
        "BM25_DOCUMENT_UPSERTED",
        document_id=normalized_document_id,
        chunk_count=len(updated_chunks),
        bm25_doc_count=len(merged_documents),
    )
    return tuple(updated_chunks)


def remove_document_chunks(document_id: str) -> int:
    normalized_document_id = normalize_document_id(document_id)
    if not bm25_index_ready():
        ensure_bm25_index_loaded(reason="document_remove")
    with _STATE_LOCK:
        if bool(_STATE["rebuilding"]):
            _wait_for_rebuild_locked()
        current_documents = tuple(_STATE["documents"])
        remaining_documents = tuple(
            document
            for document in current_documents
            if normalize_document_id((getattr(document, "metadata", {}) or {}).get("document_id")) != normalized_document_id
        )
        removed_count = max(0, len(current_documents) - len(remaining_documents))
        _STATE["documents"] = remaining_documents
        _STATE["loaded"] = True
        _STATE["last_error"] = ""
        _STATE["last_loaded_at"] = time.time()
    _persist_documents(remaining_documents)
    with _STATE_LOCK:
        _STATE["last_persisted_at"] = time.time()
    log_event(
        "BM25_DOCUMENT_REMOVED",
        document_id=normalized_document_id,
        removed_count=removed_count,
        bm25_doc_count=len(remaining_documents),
    )
    return removed_count


def accessible_bm25_documents(
    tenant_id: str,
    scope: str,
    document_id: str = "",
    user_id: str = "",
    *,
    ensure_loaded: bool = True,
) -> list[LangChainDocument]:
    documents = ensure_bm25_index_loaded(reason="query") if ensure_loaded else tuple(_STATE["documents"])
    try:
        from .vector_store import get_active_document_ids_snapshot

        active_document_ids = set(get_active_document_ids_snapshot())
    except Exception:
        active_document_ids = set()

    filtered_documents = []
    for document in list(documents or []):
        metadata = getattr(document, "metadata", {}) or {}
        normalized_document_id = normalize_document_id(metadata.get("document_id"))
        if active_document_ids and normalized_document_id not in active_document_ids:
            continue
        if matches_chunk_scope(document, tenant_id, scope, document_id, user_id):
            filtered_documents.append(document)
    return filtered_documents
