from pathlib import Path
import hashlib
import logging
import re
import time

import fitz
from langchain_community.document_loaders import PyPDFLoader

from backend.config import TEMP_FOLDER
from backend.services.document_loader import cleanup_file, download_pdf
from backend.services.document_service import (
    list_documents_for_processing,
    sync_embedding_results,
)
from backend.services.supabase_storage import SupabaseStorageError, upload_pdf
from backend.services.vector_context import get_document_context

HIGHLIGHTS_DIR = Path("temp_highlights")
HIGHLIGHTS_DIR.mkdir(parents=True, exist_ok=True)
TEMP_PROCESSING_DIR = Path(TEMP_FOLDER)
TEMP_PROCESSING_DIR.mkdir(parents=True, exist_ok=True)
logger = logging.getLogger(__name__)


def _normalize_whitespace(text: str) -> str:
    return re.sub(r"\s+", " ", (text or "")).strip()


def _display_name(file_name: str) -> str:
    base_name = Path(file_name or "").name
    return re.sub(r"^\d{10,}_", "", base_name)


def _sanitize_pdf_filename(file_name: str) -> str:
    # Keep the existing naming format, only replacing unsupported characters defensively.
    return re.sub(r"[^A-Za-z0-9._-]+", "_", Path(file_name or "").name).strip()


def _validate_pdf_upload(file_name: str, file_bytes: bytes) -> str:
    safe_name = _sanitize_pdf_filename(file_name)

    if not safe_name or not safe_name.lower().endswith(".pdf"):
        raise ValueError("Only PDF uploads are supported.")

    if not file_bytes:
        raise ValueError("Uploaded PDF is empty.")

    return safe_name


def _save_local_pdf(file_name: str, file_bytes: bytes, *, preserve_name: bool = False):
    clean_name = _sanitize_pdf_filename(file_name)
    local_name = clean_name if preserve_name else f"{int(time.time() * 1000)}_{clean_name}"
    local_path = TEMP_PROCESSING_DIR / local_name

    with open(local_path, "wb") as file_handle:
        file_handle.write(file_bytes)

    return local_path


def store_uploaded_pdf(file_name: str, file_bytes: bytes):
    safe_name = _validate_pdf_upload(file_name, file_bytes)
    local_path = None
    public_url = None
    stored_name = safe_name
    storage_backend = "local_fallback"
    should_cleanup_local = False

    try:
        upload_result = upload_pdf(file_bytes, safe_name)
        public_url = upload_result["public_url"]
        stored_name = upload_result["filename"]
        local_path = _save_local_pdf(stored_name, file_bytes, preserve_name=True)
        storage_backend = "supabase"
    except (SupabaseStorageError, RuntimeError) as exc:
        logger.warning(
            "Supabase storage unavailable for %s, falling back to local cache: %s",
            safe_name,
            exc,
        )
        local_path = _save_local_pdf(safe_name, file_bytes)
        stored_name = local_path.name
    except Exception as exc:
        logger.warning(
            "Unexpected storage failure for %s, falling back to local cache: %s",
            safe_name,
            exc,
        )
        local_path = _save_local_pdf(safe_name, file_bytes)
        stored_name = local_path.name

    return {
        "original_filename": safe_name,
        "stored_filename": stored_name,
        "public_url": public_url,
        "local_path": str(local_path),
        "storage_backend": storage_backend,
        "should_cleanup_local": should_cleanup_local,
    }


def _search_candidates(text: str):
    normalized = _normalize_whitespace(text)

    if not normalized:
        return []

    sentences = [
        sentence.strip()
        for sentence in re.split(r"(?<=[.!?])\s+", normalized)
        if len(sentence.strip()) >= 24
    ]

    candidates = sentences[:4]

    if not candidates:
        candidates.append(normalized[:180])

    if normalized[:120] not in candidates:
        candidates.append(normalized[:120])

    return [candidate for candidate in candidates if candidate]


def _get_processing_source(document):
    if document.local_source_path and Path(document.local_source_path).exists():
        return Path(document.local_source_path), None

    if document.url:
        downloaded = download_pdf(
            document.url,
            file_name=document.filename,
            target_dir=TEMP_PROCESSING_DIR,
        )
        return downloaded, downloaded

    raise FileNotFoundError(f"No processing source available for {document.filename}")


def _processing_access(document_scope: str) -> str:
    return "management" if str(document_scope or "").strip().lower() == "policy" else "employee"


def _load_pdf_pages(document, *, processing_role: str | None = None):
    source_path, temporary_path = _get_processing_source(document)
    context = get_document_context(document.id, filename=document.filename)
    document_scope = context.get("document_scope") or document.document_type or "policy"
    if processing_role:
        resolved_role = str(processing_role or "").strip().lower()
        access_value = "management" if resolved_role == "management" else "employee"
    else:
        access_value = _processing_access(document_scope)
    owner_id = str(document.uploaded_by or context.get("user_id") or "")
    user_id = owner_id if document_scope == "user_upload" else ""

    try:
        pages = PyPDFLoader(str(source_path)).load()
    finally:
        if temporary_path:
            cleanup_file(temporary_path)

    if not pages:
        raise ValueError(f"Document has no readable text: {document.original_filename}")

    for page in pages:
        page.metadata["source"] = document.filename
        page.metadata["source_name"] = document.original_filename or _display_name(document.filename)
        page.metadata["filename"] = document.filename
        page.metadata["document_id"] = str(document.id)
        page.metadata["document_filename"] = document.filename
        page.metadata["local_source_path"] = document.local_source_path or ""
        page.metadata["user_id"] = user_id
        page.metadata["uploaded_by"] = owner_id
        page.metadata["document_scope"] = document_scope
        page.metadata["scope"] = document_scope
        page.metadata["document_type"] = document.document_type or document_scope
        page.metadata["access"] = access_value
        page.metadata["storage_backend"] = document.storage_backend
        page.metadata["source_url"] = document.url or ""
        page_number = page.metadata.get("page")
        page.metadata["page_number"] = page_number + 1 if isinstance(page_number, int) else None

    return pages


def load_document_pages_for_processing(document, *, processing_role: str | None = None):
    return _load_pdf_pages(document, processing_role=processing_role)


def load_documents_from_storage():
    logger.info("Loading policy documents from metadata-backed storage.")
    loaded_documents = []
    loaded_filenames = set()
    failed_filenames = set()

    for document in list_documents_for_processing():
        try:
            loaded_documents.extend(_load_pdf_pages(document))
            loaded_filenames.add(document.filename)
        except Exception:
            failed_filenames.add(document.filename)
            logger.warning(
                "Could not load policy document %s",
                document.filename,
                exc_info=True,
            )

    return loaded_documents, loaded_filenames, failed_filenames


def finalize_embedding_metadata(chunks, loaded_filenames: set[str], failed_filenames: set[str]):
    chunk_counts = {}

    for chunk in chunks:
        source = chunk.metadata.get("source")

        if source:
            chunk_counts[source] = chunk_counts.get(source, 0) + 1

    failed_targets = set(failed_filenames)
    failed_targets.update(name for name in loaded_filenames if chunk_counts.get(name, 0) == 0)

    sync_embedding_results(chunk_counts, failed_targets)
    return chunks


def _resolve_source_path(source_path: str):
    source = Path(source_path)

    if source.exists():
        return source, None

    return None, None


def create_highlighted_pdf(source_path: str, page_index: int, chunk_text: str):
    source, temporary_source = _resolve_source_path(source_path)

    if not source:
        return None, []

    page_number = max(page_index or 0, 0)
    highlight_key = hashlib.sha1(
        f"{source.resolve()}::{page_number}::{chunk_text[:200]}".encode("utf-8")
    ).hexdigest()[:16]
    highlighted_name = f"{source.stem}_page_{page_number + 1}_{highlight_key}.pdf"
    highlighted_path = HIGHLIGHTS_DIR / highlighted_name

    document = fitz.open(source)

    try:
        if not len(document):
            return None, []

        page_number = min(page_number, len(document) - 1)
        page = document[page_number]
        rects = []

        for candidate in _search_candidates(chunk_text):
            rects = page.search_for(candidate, quads=False)
            if rects:
                break

        boxes = []
        if rects:
            page_rect = page.rect

            for rect in rects:
                annotation = page.add_highlight_annot(rect)
                annotation.update()
                boxes.append(
                    {
                        "left": rect.x0 / page_rect.width,
                        "top": rect.y0 / page_rect.height,
                        "width": rect.width / page_rect.width,
                        "height": rect.height / page_rect.height,
                    }
                )

        if highlighted_path.exists():
            highlighted_path.unlink()

        document.save(highlighted_path)
        return f"/highlights/{highlighted_name}", boxes
    finally:
        document.close()

        if temporary_source:
            cleanup_file(temporary_source)
