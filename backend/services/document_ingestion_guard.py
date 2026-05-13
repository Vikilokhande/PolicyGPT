from __future__ import annotations

import hashlib
import io
import logging
import os
import re
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from functools import lru_cache

from pypdf import PdfReader
from sqlalchemy.orm import Session

from backend.models import Document
from backend.rag.vector_adapter import text_similarity

logger = logging.getLogger(__name__)

SEMANTIC_DUPLICATE_THRESHOLD = 0.95
MAX_SEMANTIC_CANDIDATES = 30
MAX_FINGERPRINT_CHARS = 5000


@dataclass(slots=True)
class DuplicateCheckResult:
    is_duplicate: bool
    reason: str
    existing_document_id: int | None = None
    similarity: float = 0.0


def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


def compute_document_hash(file_bytes: bytes) -> str:
    return hashlib.sha256(file_bytes or b"").hexdigest()


def normalize_metadata_payload(*, visibility: str, document_type: str, uploaded_by: int | None) -> dict[str, object]:
    normalized_visibility = str(visibility or "private").strip().lower()
    if normalized_visibility not in {"private", "company"}:
        normalized_visibility = "private"

    normalized_document_type = str(document_type or "").strip().lower()
    if normalized_document_type not in {"policy", "user_upload"}:
        normalized_document_type = "policy" if normalized_visibility == "company" else "user_upload"

    return {
        "visibility": normalized_visibility,
        "document_type": normalized_document_type,
        "uploaded_by": uploaded_by,
        "timestamp_utc": _utcnow().isoformat(),
    }


def _extract_text_fingerprint(file_bytes: bytes) -> str:
    if not file_bytes:
        return ""
    try:
        reader = PdfReader(io.BytesIO(file_bytes))
    except Exception:
        return ""

    segments: list[str] = []
    for page in reader.pages[:8]:
        try:
            text = (page.extract_text() or "").strip()
        except Exception:
            text = ""
        if text:
            segments.append(text)
        if sum(len(part) for part in segments) >= MAX_FINGERPRINT_CHARS:
            break

    compact = " ".join(segments)
    compact = re.sub(r"\s+", " ", compact).strip()
    return compact[:MAX_FINGERPRINT_CHARS]


@lru_cache(maxsize=256)
def _extract_text_fingerprint_from_path(path: str) -> str:
    normalized_path = str(path or "").strip()
    if not normalized_path or not os.path.exists(normalized_path):
        return ""
    try:
        with open(normalized_path, "rb") as handle:
            return _extract_text_fingerprint(handle.read())
    except Exception:
        logger.debug("failed to extract fingerprint from %s", normalized_path, exc_info=True)
        return ""


def _candidate_documents(session: Session, *, tenant_id: str, document_type: str):
    return (
        session.query(Document)
        .filter(
            Document.tenant_id == str(tenant_id or "default"),
            Document.document_type == document_type,
            Document.embedding_status.in_(("active", "indexing")),
        )
        .order_by(Document.id.desc())
        .limit(MAX_SEMANTIC_CANDIDATES)
        .all()
    )


def _document_text_fingerprint(document: Document) -> str:
    local_source_path = str(document.local_source_path or "").strip()
    fingerprint_source = _extract_text_fingerprint_from_path(local_source_path)
    if fingerprint_source:
        return fingerprint_source

    fingerprint_source = " ".join(
        [
            str(document.original_filename or ""),
            str(document.filename or ""),
            str(document.document_hash or ""),
        ]
    )
    return re.sub(r"\s+", " ", fingerprint_source).strip()


def detect_duplicates(
    *,
    session: Session,
    file_bytes: bytes,
    document_hash: str,
    tenant_id: str,
    document_type: str,
    semantic_threshold: float = SEMANTIC_DUPLICATE_THRESHOLD,
) -> DuplicateCheckResult:
    existing_exact = (
        session.query(Document)
        .filter(
            Document.tenant_id == str(tenant_id or "default"),
            Document.document_type == document_type,
            Document.document_hash == document_hash,
        )
        .order_by(Document.id.asc())
        .first()
    )
    if existing_exact is not None:
        return DuplicateCheckResult(
            is_duplicate=True,
            reason="exact_hash_match",
            existing_document_id=existing_exact.id,
            similarity=1.0,
        )

    incoming_fingerprint = _extract_text_fingerprint(file_bytes)
    if not incoming_fingerprint:
        return DuplicateCheckResult(is_duplicate=False, reason="no_fingerprint")

    best_similarity = 0.0
    best_document_id: int | None = None
    started = time.perf_counter()
    for candidate in _candidate_documents(
        session,
        tenant_id=str(tenant_id or "default"),
        document_type=document_type,
    ):
        candidate_fp = _document_text_fingerprint(candidate)
        if not candidate_fp:
            continue
        try:
            similarity = float(text_similarity(incoming_fingerprint, candidate_fp) or 0.0)
        except Exception:
            logger.debug("semantic duplicate similarity check failed for doc_id=%s", candidate.id, exc_info=True)
            continue
        if similarity > best_similarity:
            best_similarity = similarity
            best_document_id = candidate.id
        if similarity >= float(semantic_threshold):
            logger.info(
                "INGESTION_DUPLICATE_DETECTED semantic | doc_id=%s similarity=%.4f",
                candidate.id,
                similarity,
            )
            return DuplicateCheckResult(
                is_duplicate=True,
                reason="semantic_similarity",
                existing_document_id=candidate.id,
                similarity=similarity,
            )

    elapsed_ms = round((time.perf_counter() - started) * 1000, 2)
    logger.info(
        "INGESTION_SEMANTIC_CHECK_COMPLETE | best_similarity=%.4f best_doc_id=%s elapsed_ms=%.2f",
        best_similarity,
        best_document_id,
        elapsed_ms,
    )
    return DuplicateCheckResult(
        is_duplicate=False,
        reason="no_duplicate",
        existing_document_id=best_document_id,
        similarity=best_similarity,
    )
