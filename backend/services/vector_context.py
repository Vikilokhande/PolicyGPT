import json
import threading
from pathlib import Path

VECTOR_CONTEXT_PATH = Path("vector_context.json")
_LOCK = threading.RLock()


def _read_context_map():
    if not VECTOR_CONTEXT_PATH.exists():
        return {}

    try:
        return json.loads(VECTOR_CONTEXT_PATH.read_text(encoding="utf-8"))
    except Exception:
        return {}


def get_document_context(document_id=None, filename: str | None = None):
    document_key = str(document_id) if document_id is not None else None

    with _LOCK:
        context_map = _read_context_map()

    if document_key and document_key in context_map:
        return context_map[document_key]

    if filename:
        for context in context_map.values():
            if context.get("filename") == filename:
                return context

    return {}


def register_document_context(
    document_id,
    *,
    filename: str,
    original_filename: str,
    document_scope: str,
    user_id: int | None = None,
):
    document_key = str(document_id)

    with _LOCK:
        VECTOR_CONTEXT_PATH.parent.mkdir(parents=True, exist_ok=True)
        context_map = _read_context_map()
        context_map[document_key] = {
            "document_id": document_key,
            "filename": filename,
            "original_filename": original_filename,
            "document_scope": document_scope,
            "user_id": str(user_id) if user_id is not None else "",
        }
        VECTOR_CONTEXT_PATH.write_text(
            json.dumps(context_map, indent=2, sort_keys=True),
            encoding="utf-8",
        )


def unregister_document_context(document_id):
    document_key = str(document_id)

    with _LOCK:
        context_map = _read_context_map()

        if document_key in context_map:
            context_map.pop(document_key, None)
            VECTOR_CONTEXT_PATH.write_text(
                json.dumps(context_map, indent=2, sort_keys=True),
                encoding="utf-8",
            )


def sync_document_contexts(active_contexts):
    normalized_contexts = {
        str(document_id): {
            "document_id": str(document_id),
            "filename": str((context or {}).get("filename") or ""),
            "original_filename": str((context or {}).get("original_filename") or ""),
            "document_scope": str((context or {}).get("document_scope") or ""),
            "user_id": str((context or {}).get("user_id") or ""),
        }
        for document_id, context in (active_contexts or {}).items()
        if str(document_id).strip()
    }

    with _LOCK:
        existing_contexts = _read_context_map()

        if existing_contexts == normalized_contexts:
            return False

        VECTOR_CONTEXT_PATH.parent.mkdir(parents=True, exist_ok=True)
        VECTOR_CONTEXT_PATH.write_text(
            json.dumps(normalized_contexts, indent=2, sort_keys=True),
            encoding="utf-8",
        )
        return True
