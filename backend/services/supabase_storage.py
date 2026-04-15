import logging
import re
import time
from functools import lru_cache
from pathlib import Path
from threading import RLock
from urllib.parse import quote, unquote, urlparse

from backend.config import (
    MAX_PDF_SIZE_BYTES,
    SUPABASE_BUCKET,
    SUPABASE_SERVICE_ROLE_KEY,
    SUPABASE_URL,
)

logger = logging.getLogger(__name__)

try:
    from supabase import create_client
except Exception:  # pragma: no cover - fallback path when dependency is absent
    create_client = None


class SupabaseStorageError(Exception):
    """Raised when the Supabase storage flow cannot complete."""


SIGNED_URL_TTL_SECONDS = 600
_SUPABASE_FILE_LIST_LOCK = RLock()
_SUPABASE_FILE_LIST_CACHE = {"loaded": False, "loaded_at": 0.0, "value": tuple()}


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

def _strip_timestamp_prefix(name: str) -> str:
    """Remove a leading 13-digit millisecond-epoch timestamp prefix (e.g. '1775061155301_')."""
    import re as _re
    return _re.sub(r"^\d{13}_", "", name)


def _build_storage_name(file_name: str) -> str:
    source = _validate_pdf_filename(file_name)
    # Strip any existing timestamp prefix to avoid double-prefixing on re-upload.
    clean_source = _strip_timestamp_prefix(Path(source).name)
    stem = re.sub(r"[^A-Za-z0-9._-]+", "_", Path(clean_source).stem).strip("._")
    stem = stem or "policy_document"
    timestamp = int(time.time() * 1000)
    return f"{timestamp}_{stem}.pdf"


def _normalize_public_url(public_url) -> str:
    if isinstance(public_url, str):
        return public_url.strip()

    if isinstance(public_url, dict):
        data = public_url.get("data")
        if isinstance(data, dict):
            resolved = data.get("publicUrl") or data.get("publicURL")
            if resolved:
                return str(resolved).strip()

        resolved = public_url.get("publicUrl") or public_url.get("publicURL") or public_url.get("signedURL")
        if resolved:
            return str(resolved).strip()

    resolved = getattr(public_url, "publicUrl", None) or getattr(public_url, "publicURL", None)
    return str(resolved).strip() if resolved else ""


def _normalize_signed_url(signed_url) -> str:
    if isinstance(signed_url, str):
        return signed_url.strip()

    if isinstance(signed_url, dict):
        data = signed_url.get("data")
        if isinstance(data, dict):
            resolved = (
                data.get("signedURL")
                or data.get("signedUrl")
                or data.get("signed_url")
                or data.get("signedPath")
            )
            if resolved:
                return str(resolved).strip()

        resolved = (
            signed_url.get("signedURL")
            or signed_url.get("signedUrl")
            or signed_url.get("signed_url")
            or signed_url.get("signedPath")
        )
        if resolved:
            return str(resolved).strip()

    return ""


def _is_valid_http_url(value: str) -> bool:
    parsed = urlparse((value or "").strip())
    return parsed.scheme in {"http", "https"} and bool(parsed.netloc)


def _is_supabase_storage_url(value: str) -> bool:
    parsed = urlparse((value or "").strip())
    base_host = urlparse((SUPABASE_URL or "").strip()).netloc
    return bool(parsed.netloc and base_host and parsed.netloc == base_host and "/storage/v1/object/" in parsed.path)


def _fallback_public_url(file_name: str) -> str:
    base_url = (SUPABASE_URL or "").rstrip("/")
    encoded_name = quote(file_name, safe="/._-")
    return f"{base_url}/storage/v1/object/public/{SUPABASE_BUCKET}/{encoded_name}"


def _authenticated_object_url(file_name: str) -> str:
    base_url = (SUPABASE_URL or "").rstrip("/")
    encoded_name = quote(file_name, safe="/._-")
    return f"{base_url}/storage/v1/object/authenticated/{SUPABASE_BUCKET}/{encoded_name}"


def get_storage_auth_headers() -> dict[str, str]:
    return {
        "apikey": SUPABASE_SERVICE_ROLE_KEY,
        "Authorization": f"Bearer {SUPABASE_SERVICE_ROLE_KEY}",
    }


def _extract_storage_object_path(url_or_path: str) -> str:
    raw_value = str(url_or_path or "").strip()

    if not raw_value:
        return ""

    parsed = urlparse(raw_value)

    if parsed.scheme not in {"http", "https"}:
        return raw_value

    path_parts = [part for part in parsed.path.split("/") if part]
    markers = {"public", "authenticated", "sign"}

    for index, part in enumerate(path_parts):
        if part in markers and len(path_parts) > index + 1 and path_parts[index + 1] == SUPABASE_BUCKET:
            return unquote("/".join(path_parts[index + 2:]))

    return ""


def _resolve_public_url(client, file_name: str) -> str:
    raw_public_url = client.storage.from_(SUPABASE_BUCKET).get_public_url(file_name)
    public_url = _normalize_public_url(raw_public_url)

    if not public_url:
        logger.warning("Supabase get_public_url returned an empty value for %s", file_name)
        public_url = _fallback_public_url(file_name)

    if not _is_valid_http_url(public_url):
        logger.warning("Supabase returned an invalid public URL for %s: %s", file_name, public_url)
        public_url = _fallback_public_url(file_name)

    return public_url


def _resolve_signed_url(client, file_name: str) -> str:
    try:
        raw_signed_url = client.storage.from_(SUPABASE_BUCKET).create_signed_url(
            file_name,
            SIGNED_URL_TTL_SECONDS,
        )
    except Exception:
        logger.warning("Supabase signed URL generation failed for %s", file_name, exc_info=True)
        return ""

    signed_url = _normalize_signed_url(raw_signed_url)

    if not signed_url:
        return ""

    if signed_url.startswith("/"):
        return f"{SUPABASE_URL.rstrip('/')}{signed_url}"

    return signed_url if _is_valid_http_url(signed_url) else ""


def _normalize_storage_list(items) -> tuple:
    return tuple(items or ())


def _set_cached_pdf_list(items) -> list:
    normalized_items = _normalize_storage_list(items)
    with _SUPABASE_FILE_LIST_LOCK:
        _SUPABASE_FILE_LIST_CACHE["loaded"] = True
        _SUPABASE_FILE_LIST_CACHE["loaded_at"] = time.time()
        _SUPABASE_FILE_LIST_CACHE["value"] = normalized_items
    return list(normalized_items)


def get_cached_pdf_list() -> list:
    with _SUPABASE_FILE_LIST_LOCK:
        if not _SUPABASE_FILE_LIST_CACHE["loaded"]:
            return []
        return list(_SUPABASE_FILE_LIST_CACHE["value"])


def has_cached_pdf_list() -> bool:
    with _SUPABASE_FILE_LIST_LOCK:
        return bool(_SUPABASE_FILE_LIST_CACHE["loaded"])


def refresh_pdf_list_cache() -> list:
    client = _get_client()

    try:
        items = client.storage.from_(SUPABASE_BUCKET).list()
    except Exception as exc:
        logger.exception("Could not list Supabase PDFs.")
        raise SupabaseStorageError("Supabase list failed.") from exc

    return _set_cached_pdf_list(items)


def _update_cached_pdf_item(file_name: str, *, present: bool):
    normalized_name = str(file_name or "").strip()
    if not normalized_name:
        return

    with _SUPABASE_FILE_LIST_LOCK:
        if not _SUPABASE_FILE_LIST_CACHE["loaded"]:
            return

        current_items = list(_SUPABASE_FILE_LIST_CACHE["value"])
        filtered_items = []
        found = False

        for item in current_items:
            item_name = ""
            if isinstance(item, dict):
                item_name = str(
                    item.get("name")
                    or item.get("filename")
                    or item.get("path")
                    or item.get("Key")
                    or ""
                ).strip()
            else:
                item_name = str(getattr(item, "name", None) or item or "").strip()

            if Path(item_name).name == normalized_name:
                found = True
                if not present:
                    continue

            filtered_items.append(item)

        if present and not found:
            filtered_items.append({"name": normalized_name})

        _SUPABASE_FILE_LIST_CACHE["loaded_at"] = time.time()
        _SUPABASE_FILE_LIST_CACHE["value"] = tuple(filtered_items)


@lru_cache(maxsize=1)
def _get_client():
    if create_client is None:
        raise SupabaseStorageError("Supabase client library is not installed.")

    if not SUPABASE_URL or not SUPABASE_SERVICE_ROLE_KEY or not SUPABASE_BUCKET:
        raise SupabaseStorageError("Supabase storage is not configured.")

    try:
        return create_client(SUPABASE_URL, SUPABASE_SERVICE_ROLE_KEY)
    except Exception as exc:
        logger.exception("Supabase client initialization failed.")
        raise SupabaseStorageError("Supabase client initialization failed.") from exc


def resolve_storage_download_target(url_or_path: str, file_name: str = "") -> dict[str, object]:
    source_url = str(url_or_path or "").strip()

    if not _is_supabase_storage_url(source_url):
        return {
            "storage_path": "",
            "headers": {},
            "urls": [source_url] if _is_valid_http_url(source_url) else [],
        }

    storage_path = _extract_storage_object_path(source_url) or _validate_pdf_filename(file_name or url_or_path)
    client = _get_client()
    signed_url = _resolve_signed_url(client, storage_path)
    authenticated_url = _authenticated_object_url(storage_path)
    public_url = _resolve_public_url(client, storage_path)

    urls = []
    seen = set()

    for candidate in [signed_url, source_url, authenticated_url, public_url]:
        normalized_candidate = str(candidate or "").strip()

        if not normalized_candidate or normalized_candidate in seen:
            continue

        if _is_valid_http_url(normalized_candidate):
            urls.append(normalized_candidate)
            seen.add(normalized_candidate)

    return {
        "storage_path": storage_path,
        "headers": get_storage_auth_headers(),
        "urls": urls,
    }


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
        public_url = _resolve_public_url(client, storage_name) or _authenticated_object_url(storage_name)
    except Exception as exc:
        logger.exception("Supabase upload failed for %s", original_name)
        raise SupabaseStorageError("Supabase upload failed.") from exc

    if not public_url:
        raise SupabaseStorageError("Supabase did not return a storage URL.")

    _update_cached_pdf_item(storage_name, present=True)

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
        _update_cached_pdf_item(target_name, present=False)
        logger.info(
            "DOCUMENT_DELETED | storage_backend=supabase filename=%s bucket=%s",
            target_name,
            SUPABASE_BUCKET,
        )
    except Exception as exc:
        logger.exception("Supabase delete failed for %s", target_name)
        raise SupabaseStorageError("Supabase delete failed.") from exc


def list_pdfs(*, force_refresh: bool = False):
    if force_refresh:
        return refresh_pdf_list_cache()

    if has_cached_pdf_list():
        return get_cached_pdf_list()

    return refresh_pdf_list_cache()
