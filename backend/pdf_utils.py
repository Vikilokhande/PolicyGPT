from pathlib import Path
import hashlib
import logging
import re
import time

import fitz
from langchain_community.document_loaders import PyPDFLoader
from langchain_core.documents import Document as LangChainDocument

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
    file_path = document.filename or ""

    # 1) Try local file first
    if document.local_source_path and Path(document.local_source_path).exists():
        logger.info(
            "DOCUMENT_SOURCE_DEBUG | source=local_path file=%s", file_path,
        )
        return Path(document.local_source_path), None

    # 2) Try existing URL (public / previously stored Supabase URL)
    if document.url:
        try:
            downloaded = download_pdf(
                document.url,
                file_name=document.filename,
                target_dir=TEMP_PROCESSING_DIR,
            )
            logger.info(
                "DOCUMENT_SOURCE_DEBUG | source=url file=%s url=%s",
                file_path, document.url[:120],
            )
            return downloaded, downloaded
        except Exception as url_exc:
            logger.warning(
                "DOCUMENT_SOURCE_DEBUG | url_download_failed file=%s error=%s — falling back to Supabase direct fetch",
                file_path, url_exc,
            )

    # 3) SUPABASE DIRECT FETCH FALLBACK ── MySQL metadata → Supabase storage
    #    This is the critical path: the document exists in Supabase Storage
    #    under `filename` (the storage key), so we generate a signed URL and
    #    download it even when `url` is empty or stale.
    #    We also trigger this for rows where storage_backend is NULL/blank or
    #    "local_fallback" but the filename looks like a timestamped Supabase key
    #    (13-digit epoch prefix), because those were successfully uploaded but
    #    the metadata column was not updated correctly.
    _backend = str(document.storage_backend or "").strip().lower()
    _looks_like_supabase_key = bool(file_path and re.match(r"^\d{13}_", Path(file_path).name))
    if file_path and (_backend == "supabase" or _looks_like_supabase_key):
        import requests as _requests
        from backend.config import SUPABASE_BUCKET
        from backend.services.supabase_storage import (
            _get_client,
            _resolve_signed_url,
            _resolve_public_url,
            get_storage_auth_headers,
        )

        bucket = SUPABASE_BUCKET or "policy-documents"
        logger.info(
            "SUPABASE_DIRECT_FETCH | file=%s bucket=%s — attempting signed URL",
            file_path, bucket,
        )

        try:
            client = _get_client()

            # Prefer a signed URL (works for private buckets)
            file_url = _resolve_signed_url(client, file_path)
            if not file_url:
                file_url = _resolve_public_url(client, file_path)

            if not file_url:
                raise RuntimeError("Could not generate any download URL from Supabase")

            logger.info(
                "SUPABASE_FETCH_DEBUG", extra={
                    "file_path": file_path,
                    "url_generated": True,
                    "download_status": "pending",
                    "doc_chunks": 0,
                },
            )

            # Download with retry — Supabase can return a truncated response on first try
            headers = get_storage_auth_headers()
            pdf_bytes = None
            last_exc = None
            for attempt in range(3):
                try:
                    response = _requests.get(
                        file_url,
                        headers=headers,
                        timeout=(10, 60),
                        stream=True,
                    )
                    if response.status_code != 200:
                        raise RuntimeError(
                            f"Supabase download returned HTTP {response.status_code} for {file_path}"
                        )
                    # Read all bytes via streaming to avoid truncation
                    chunks = []
                    for chunk in response.iter_content(chunk_size=65536):
                        if chunk:
                            chunks.append(chunk)
                    candidate_bytes = b"".join(chunks)

                    # Validate: must start with PDF magic bytes and be at least 1 KB
                    if len(candidate_bytes) < 1024:
                        raise ValueError(
                            f"Downloaded file too small ({len(candidate_bytes)} bytes) — likely truncated"
                        )
                    if not candidate_bytes[:4] == b"%PDF":
                        raise ValueError(
                            f"Downloaded file does not start with %PDF magic bytes — likely corrupt"
                        )

                    pdf_bytes = candidate_bytes
                    break  # Success
                except (ValueError, RuntimeError) as retry_exc:
                    last_exc = retry_exc
                    logger.warning(
                        "SUPABASE_DOWNLOAD_RETRY | attempt=%d/%d file=%s reason=%s",
                        attempt + 1, 3, file_path, retry_exc,
                    )
                    import time as _time
                    _time.sleep(1.5 * (attempt + 1))  # Back-off: 1.5s, 3s

            if pdf_bytes is None:
                raise RuntimeError(
                    f"All download attempts failed for {file_path}: {last_exc}"
                )

            # Write validated bytes to temp file for PyPDFLoader
            download_path = TEMP_PROCESSING_DIR / f"{int(time.time() * 1000)}_{Path(file_path).name}"
            download_path.parent.mkdir(parents=True, exist_ok=True)
            with open(download_path, "wb") as fh:
                fh.write(pdf_bytes)

            logger.info(
                "SUPABASE_FETCH_DEBUG", extra={
                    "file_path": file_path,
                    "url_generated": True,
                    "download_status": 200,
                    "doc_chunks": 0,
                    "bytes": len(pdf_bytes),
                },
            )

            return download_path, download_path

        except Exception as sb_exc:
            logger.error(
                "SUPABASE_DIRECT_FETCH | FAILED file=%s error=%s", file_path, sb_exc,
                exc_info=True,
            )

    raise FileNotFoundError(f"No processing source available for {document.filename}")



def _processing_access(document_scope: str) -> str:
    return "management" if str(document_scope or "").strip().lower() == "policy" else "employee"


def _extracted_text_length(pages) -> int:
    return sum(len(_normalize_whitespace(getattr(page, "page_content", ""))) for page in (pages or []))


def _load_pdf_pages_with_pymupdf(source_path: Path):
    fallback_pages = []
    used_ocr = False

    with fitz.open(str(source_path)) as pdf_document:
        for page_index in range(pdf_document.page_count):
            pdf_page = pdf_document.load_page(page_index)
            page_text = _normalize_whitespace(pdf_page.get_text("text"))

            if not page_text and hasattr(pdf_page, "get_textpage_ocr"):
                try:
                    text_page = pdf_page.get_textpage_ocr()
                    page_text = _normalize_whitespace(text_page.extractText() if text_page is not None else "")
                    used_ocr = used_ocr or bool(page_text)
                except Exception as ocr_exc:
                    logger.info(
                        "PDF_OCR_SKIPPED | file=%s page=%s error=%s",
                        source_path.name,
                        page_index + 1,
                        ocr_exc,
                    )

            fallback_pages.append(
                LangChainDocument(
                    page_content=page_text,
                    metadata={"page": page_index},
                )
            )

    return fallback_pages, ("pymupdf_ocr" if used_ocr else "pymupdf_text")


def _load_pdf_pages(document, *, processing_role: str | None = None):
    source_path, temporary_path = _get_processing_source(document)
    context = get_document_context(document.id, filename=document.filename)
    document_scope = context.get("document_scope") or document.document_type or "policy"
    visibility = "company" if str(document_scope or "").strip().lower() == "policy" else "private"
    if processing_role:
        resolved_role = str(processing_role or "").strip().lower()
        access_value = "management" if resolved_role == "management" else "employee"
    else:
        access_value = _processing_access(document_scope)
    owner_id = str(document.uploaded_by or context.get("user_id") or "")
    user_id = owner_id if document_scope == "user_upload" else ""

    pypdf_error = None
    pages = []

    try:
        try:
            pages = PyPDFLoader(str(source_path)).load()
        except Exception as pdf_exc:
            pypdf_error = pdf_exc
            logger.warning(
                "PDF_PRIMARY_EXTRACT_FAILED | document_id=%s file=%s error=%s",
                document.id,
                document.original_filename or document.filename,
                pdf_exc,
            )

        extracted_length = _extracted_text_length(pages)
        logger.info(
            "PDF_TEXT_LENGTH | document_id=%s file=%s extractor=pypdfloader chars=%s",
            document.id,
            document.original_filename or document.filename,
            extracted_length,
        )

        if extracted_length == 0:
            fallback_pages, fallback_extractor = _load_pdf_pages_with_pymupdf(source_path)
            fallback_length = _extracted_text_length(fallback_pages)
            logger.info(
                "PDF_TEXT_LENGTH | document_id=%s file=%s extractor=%s chars=%s",
                document.id,
                document.original_filename or document.filename,
                fallback_extractor,
                fallback_length,
            )
            if fallback_length > 0:
                pages = fallback_pages
                extracted_length = fallback_length

        if not pages or extracted_length == 0:
            if pypdf_error:
                exc_type_name = type(pypdf_error).__name__
                if "PdfStreamError" in exc_type_name or "PdfReadError" in exc_type_name or "Stream" in str(pypdf_error):
                    raise ValueError(
                        f"PDF is unreadable or contains no extractable text ({document.original_filename or document.filename}): {pypdf_error}"
                    ) from pypdf_error

            raise ValueError(f"Document has no readable text: {document.original_filename}")
    finally:
        if temporary_path:
            cleanup_file(temporary_path)

    for page in pages:
        page.metadata["source"] = document.filename
        page.metadata["source_name"] = document.original_filename or _display_name(document.filename)
        page.metadata["filename"] = document.filename
        page.metadata["document_id"] = str(document.id)   # Always str
        page.metadata["document_filename"] = document.filename
        page.metadata["local_source_path"] = document.local_source_path or ""
        page.metadata["user_id"] = user_id
        page.metadata["uploaded_by"] = owner_id
        page.metadata["tenant_id"] = str(getattr(document, "tenant_id", None) or "default")  # CRITICAL
        page.metadata["document_scope"] = document_scope
        page.metadata["scope"] = document_scope
        page.metadata["document_type"] = document.document_type or document_scope
        page.metadata["visibility"] = visibility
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

    import requests
    from backend.config import SUPABASE_BUCKET
    from backend.services.supabase_storage import _get_client
    
    all_candidates = list_documents_for_processing()
    count_before = len(all_candidates)

    client = _get_client()
    bucket = SUPABASE_BUCKET or "policy-documents"

    for document in all_candidates:
        file_path = document.filename
        if not file_path:
            continue
            
        try:
            # STEP 2 — GENERATE DOWNLOAD URL
            try:
                url_resp = client.storage.from_(bucket).create_signed_url(file_path, expires_in=3600)
                file_url = url_resp.get("signedURL") if isinstance(url_resp, dict) else None
            except Exception:
                file_url = None
                
            if not file_url:
                file_url = client.storage.from_(bucket).get_public_url(file_path)

            if not file_url:
                logger.warning(f"Could not generate URL for {file_path}")
                failed_filenames.add(file_path)
                continue

            # STEP 3 — DOWNLOAD FILE
            response = requests.get(file_url)
            if response.status_code != 200:
                logger.warning(f"Failed to download file: {file_path}")
                failed_filenames.add(file_path)
                continue

            # STEP 4 — LOAD PDF CONTENT
            # Save downloaded bytes to temp file because LangChain PyPDFLoader requires str paths
            download_path = TEMP_PROCESSING_DIR / f"{int(time.time() * 1000)}_{Path(file_path).name}"
            with open(download_path, "wb") as f:
                f.write(response.content)

            try:
                loader = PyPDFLoader(str(download_path))
                docs = loader.load()
            finally:
                cleanup_file(download_path)

            # STEP 5 — ADD DEBUG LOGS
            logger.info("SUPABASE_FETCH_DEBUG", extra={
                "file_path": file_path,
                "url_generated": bool(file_url),
                "download_status": response.status_code,
                "doc_chunks": len(docs)
            })

            # Add context metadata just like _load_pdf_pages
            context = get_document_context(document.id, filename=file_path)
            document_scope = context.get("document_scope") or document.document_type or "policy"
            owner_id = str(document.uploaded_by or context.get("user_id") or "")
            user_id = owner_id if document_scope == "user_upload" else ""
            access_value = _processing_access(document_scope)
            
            for page in docs:
                page.metadata["source"] = document.filename
                page.metadata["source_name"] = document.original_filename or _display_name(document.filename)
                page.metadata["filename"] = document.filename
                page.metadata["document_id"] = str(document.id)  # Always str
                page.metadata["document_filename"] = document.filename
                page.metadata["local_source_path"] = document.local_source_path or ""
                page.metadata["user_id"] = user_id
                page.metadata["uploaded_by"] = owner_id
                page.metadata["tenant_id"] = str(getattr(document, "tenant_id", None) or "default")  # CRITICAL
                page.metadata["document_scope"] = document_scope
                page.metadata["scope"] = document_scope
                page.metadata["document_type"] = document.document_type or document_scope
                page.metadata["visibility"] = "company" if document_scope == "policy" else "private"
                page.metadata["access"] = access_value
                page.metadata["storage_backend"] = document.storage_backend
                page.metadata["source_url"] = file_url
                page_number = page.metadata.get("page")
                page.metadata["page_number"] = page_number + 1 if isinstance(page_number, int) else None

            loaded_documents.extend(docs)
            loaded_filenames.add(file_path)

        except Exception as e:
            logger.warning(f"Error processing {file_path}: {e}")
            failed_filenames.add(file_path)

    # STEP 7 — CHECK FILTERING LOGIC
    count_after = len(loaded_filenames)
    logger.info("DOCUMENT_FILTER_DEBUG", extra={
        "before_filter": count_before,
        "after_filter": count_after
    })

    # STEP 6 — ENSURE DOCUMENTS ARE RETURNED
    if not loaded_documents:
        logger.warning("Supabase returned 0 documents after fetch")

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
