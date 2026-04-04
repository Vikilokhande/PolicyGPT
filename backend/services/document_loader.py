import logging
import time
from pathlib import Path

import requests

from backend.config import TEMP_FOLDER

logger = logging.getLogger(__name__)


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


def download_pdf(url: str, file_name: str = "document.pdf", target_dir: str | Path = TEMP_FOLDER):
    if not url:
        raise ValueError("A document URL is required.")

    target_path = Path(target_dir)
    target_path.mkdir(parents=True, exist_ok=True)

    download_path = target_path / _unique_file_name(file_name)

    try:
        with requests.get(url, timeout=60, stream=True) as response:
            response.raise_for_status()

            with open(download_path, "wb") as file_handle:
                for chunk in response.iter_content(chunk_size=1024 * 1024):
                    if chunk:
                        file_handle.write(chunk)

        if not download_path.exists() or download_path.stat().st_size == 0:
            raise RuntimeError("Downloaded PDF is empty.")

        if not _looks_like_pdf(download_path):
            raise RuntimeError("Downloaded file is not a valid PDF.")
    except Exception as exc:
        cleanup_file(download_path)
        logger.exception("Failed to download PDF from %s", url)
        raise RuntimeError("Failed to download PDF for processing.") from exc

    return download_path


def cleanup_file(path: str | Path):
    try:
        file_path = Path(path)
        file_path.unlink(missing_ok=True)

        if file_path.parent.exists() and not any(file_path.parent.iterdir()):
            # Keep the temp root tidy when files are downloaded one at a time.
            if file_path.parent.name != Path(TEMP_FOLDER).name:
                file_path.parent.rmdir()
    except Exception:
        logger.warning("Could not clean up temporary file: %s", path, exc_info=True)
