import logging
import time
from pathlib import Path
from urllib.parse import parse_qsl, quote, urlencode, urlparse, urlunparse

import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

from backend.config import TEMP_FOLDER
from backend.services.supabase_storage import resolve_storage_download_target

logger = logging.getLogger(__name__)
DOWNLOAD_CONNECT_TIMEOUT_SECONDS = 10
DOWNLOAD_READ_TIMEOUT_SECONDS = 45
MAX_DOWNLOAD_ATTEMPTS = 3
DOWNLOAD_RETRY_DELAY_SECONDS = 1.5
DOWNLOAD_REQUEST_HEADERS = {
    "User-Agent": "DockTalk/1.0",
    "Accept": "application/pdf,application/octet-stream;q=0.9,*/*;q=0.8",
}


def _unique_file_name(file_name: str) -> str:
    clean_name = Path(file_name or "document.pdf").name

    if not clean_name.lower().endswith(".pdf"):
        clean_name = f"{Path(clean_name).stem or 'document'}.pdf"

    if clean_name[:13].isdigit() and "_" in clean_name:
        return clean_name

    return f"{int(time.time() * 1000)}_{clean_name}"


def _looks_like_pdf(path: str | Path) -> bool:
    try:
        with open(path, "rb") as file_handle:
            return file_handle.read(5) == b"%PDF-"
    except Exception:
        return False


def _validated_download_url(url: str) -> str:
    parsed = urlparse((url or "").strip())

    if parsed.scheme not in {"http", "https"} or not parsed.netloc:
        raise ValueError("A valid HTTP(S) document URL is required.")

    # Encode unsafe path/query characters so Supabase public URLs with spaces still download correctly.
    encoded_path = quote(parsed.path or "", safe="/%._-~")
    encoded_query = urlencode(parse_qsl(parsed.query, keep_blank_values=True), doseq=True)
    return urlunparse(parsed._replace(path=encoded_path, query=encoded_query))


def _build_retry_session() -> requests.Session:
    retry_policy = Retry(
        total=MAX_DOWNLOAD_ATTEMPTS,
        connect=MAX_DOWNLOAD_ATTEMPTS,
        read=MAX_DOWNLOAD_ATTEMPTS,
        status=MAX_DOWNLOAD_ATTEMPTS,
        backoff_factor=DOWNLOAD_RETRY_DELAY_SECONDS,
        allowed_methods=frozenset({"GET", "HEAD"}),
        # NOTE: 400 (Bad Request) is intentionally excluded — it is a permanent client error
        # (e.g. wrong filename/URL in Supabase) and retrying it wastes time.
        # Only retry on server-side transient errors (5xx) and rate-limit codes.
        status_forcelist=(408, 425, 429, 500, 502, 503, 504),
        raise_on_status=False,
        respect_retry_after_header=True,
    )
    adapter = HTTPAdapter(max_retries=retry_policy)
    session = requests.Session()
    session.mount("http://", adapter)
    session.mount("https://", adapter)
    return session


def _response_looks_like_pdf(response: requests.Response) -> bool:
    content_type = str(response.headers.get("Content-Type") or "").lower()
    return "pdf" in content_type or "octet-stream" in content_type or not content_type


def _download_with_candidates(
    session: requests.Session,
    candidate_urls: list[str],
    candidate_headers: dict[str, str],
    download_path: Path,
):
    last_error = None

    for candidate_url in candidate_urls:
        safe_url = _validated_download_url(candidate_url)
        headers = {
            **DOWNLOAD_REQUEST_HEADERS,
            **candidate_headers,
        }

        logger.info("Attempting PDF download from %s", safe_url)

        for attempt in range(1, MAX_DOWNLOAD_ATTEMPTS + 1):
            try:
                with session.get(
                    safe_url,
                    timeout=(DOWNLOAD_CONNECT_TIMEOUT_SECONDS, DOWNLOAD_READ_TIMEOUT_SECONDS),
                    headers=headers,
                    stream=True,
                ) as response:
                    if response.status_code >= 400:
                        response_preview = (response.text or "")[:300]
                        raise requests.HTTPError(
                            f"HTTP {response.status_code} while downloading PDF from {safe_url}: {response_preview}",
                            response=response,
                        )

                    if not _response_looks_like_pdf(response):
                        raise RuntimeError(
                            f"Unexpected content type while downloading PDF from {safe_url}: "
                            f"{response.headers.get('Content-Type', '')}"
                        )

                    with open(download_path, "wb") as file_handle:
                        for chunk in response.iter_content(chunk_size=1024 * 1024):
                            if chunk:
                                file_handle.write(chunk)

                return safe_url
            except Exception as exc:
                last_error = exc
                cleanup_file(download_path)
                logger.warning(
                    "PDF download attempt %s/%s failed for %s",
                    attempt,
                    MAX_DOWNLOAD_ATTEMPTS,
                    safe_url,
                    exc_info=True,
                )
                if attempt < MAX_DOWNLOAD_ATTEMPTS:
                    time.sleep(DOWNLOAD_RETRY_DELAY_SECONDS * attempt)

    if last_error is None:
        raise RuntimeError("No download URL candidates were available.")

    raise last_error


def download_pdf(url: str, file_name: str = "document.pdf", target_dir: str | Path = TEMP_FOLDER):
    if not url:
        raise ValueError("A document URL is required.")

    target_path = Path(target_dir)
    target_path.mkdir(parents=True, exist_ok=True)

    download_path = target_path / _unique_file_name(file_name)
    session = _build_retry_session()

    try:
        download_target = resolve_storage_download_target(url, file_name=file_name)
        candidate_urls = download_target.get("urls") or [url]
        candidate_headers = download_target.get("headers") or {}

        successful_url = _download_with_candidates(
            session,
            candidate_urls,
            candidate_headers,
            download_path,
        )

        if not download_path.exists() or download_path.stat().st_size == 0:
            raise RuntimeError("Downloaded PDF is empty.")

        if not _looks_like_pdf(download_path):
            raise RuntimeError("Downloaded file is not a valid PDF.")
        logger.info("PDF download completed successfully from %s", successful_url)
    except Exception as exc:
        cleanup_file(download_path)
        logger.exception("Failed to download PDF from %s", url)
        raise RuntimeError(f"Failed to download PDF for processing: {exc}") from exc
    finally:
        session.close()

    return download_path


def cleanup_file(path: str | Path):
    try:
        file_path = Path(path)
        existed = file_path.exists()
        file_path.unlink(missing_ok=True)

        if file_path.parent.exists() and not any(file_path.parent.iterdir()):
            # Keep the temp root tidy when files are downloaded one at a time.
            if file_path.parent.name != Path(TEMP_FOLDER).name:
                file_path.parent.rmdir()
        if existed:
            logger.info("DOCUMENT_DELETED | storage_backend=local_temp path=%s", file_path)
    except Exception:
        logger.warning("Could not clean up temporary file: %s", path, exc_info=True)
