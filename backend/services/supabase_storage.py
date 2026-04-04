import logging
import re
import time
from pathlib import Path

from backend.config import MAX_PDF_SIZE_BYTES, SUPABASE_BUCKET, SUPABASE_KEY, SUPABASE_URL

logger = logging.getLogger(__name__)

try:
    from supabase import create_client
except Exception:  # pragma: no cover - fallback path when dependency is absent
    create_client = None


class SupabaseStorageError(Exception):
    """Raised when the Supabase storage flow cannot complete."""


def _validate_pdf_filename(file_name: str) -> str:
    safe_name = Path(file_name or "").name.strip()

    if not safe_name or not safe_name.lower().endswith(".pdf"):
        raise ValueError("Only PDF uploads are supported.")

    return safe_name


def _validate_pdf_payload(file_bytes: bytes):
    if not file_bytes:
        raise ValueError("Uploaded PDF is empty.")

    if len(file_bytes) > MAX_PDF_SIZE_BYTES:
        raise ValueError("Uploaded PDF exceeds the 50 MB size limit.")


def _build_storage_name(file_name: str) -> str:
    source = _validate_pdf_filename(file_name)
    stem = re.sub(r"[^A-Za-z0-9._-]+", "_", Path(source).stem).strip("._")
    stem = stem or "policy_document"
    timestamp = int(time.time() * 1000)
    return f"{timestamp}_{stem}.pdf"


def _get_client():
    if create_client is None:
        raise SupabaseStorageError("Supabase client library is not installed.")

    if not SUPABASE_URL or not SUPABASE_KEY or not SUPABASE_BUCKET:
        raise SupabaseStorageError("Supabase storage is not configured.")

    return create_client(SUPABASE_URL, SUPABASE_KEY)


def _upload_response_is_valid(upload_response, expected_name: str) -> bool:
    if upload_response is None:
        return True

    if isinstance(upload_response, dict):
        if upload_response.get("error"):
            return False

        resolved_name = (
            upload_response.get("path")
            or upload_response.get("fullPath")
            or upload_response.get("full_path")
            or upload_response.get("Key")
        )
        if resolved_name:
            return Path(str(resolved_name)).name == expected_name

        return True

    response_error = getattr(upload_response, "error", None)
    if response_error:
        return False

    resolved_name = (
        getattr(upload_response, "path", None)
        or getattr(upload_response, "fullPath", None)
        or getattr(upload_response, "full_path", None)
        or getattr(upload_response, "key", None)
    )
    if resolved_name:
        return Path(str(resolved_name)).name == expected_name

    return True


def upload_pdf(file_bytes: bytes, file_name: str):
    original_name = _validate_pdf_filename(file_name)
    _validate_pdf_payload(file_bytes)

    storage_name = _build_storage_name(original_name)
    client = _get_client()

    try:
        upload_response = client.storage.from_(SUPABASE_BUCKET).upload(
            path=storage_name,
            file=file_bytes,
            file_options={
                "content-type": "application/pdf",
                "upsert": False,
            },
        )
        if not _upload_response_is_valid(upload_response, storage_name):
            raise SupabaseStorageError("Supabase upload response did not confirm the stored file.")
        public_url = client.storage.from_(SUPABASE_BUCKET).get_public_url(storage_name)
    except Exception as exc:
        logger.exception("Supabase upload failed for %s", original_name)
        raise SupabaseStorageError("Supabase upload failed.") from exc

    if not public_url:
        raise SupabaseStorageError("Supabase did not return a public URL.")

    return {
        "original_filename": original_name,
        "filename": storage_name,
        "public_url": public_url,
    }


def delete_pdf(file_name: str):
    target_name = _validate_pdf_filename(file_name)
    client = _get_client()

    try:
        client.storage.from_(SUPABASE_BUCKET).remove([target_name])
    except Exception as exc:
        logger.exception("Supabase delete failed for %s", target_name)
        raise SupabaseStorageError("Supabase delete failed.") from exc


def list_pdfs():
    client = _get_client()

    try:
        items = client.storage.from_(SUPABASE_BUCKET).list()
    except Exception as exc:
        logger.exception("Could not list Supabase PDFs.")
        raise SupabaseStorageError("Supabase list failed.") from exc

    return items or []
