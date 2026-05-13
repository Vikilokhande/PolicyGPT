from pathlib import Path
import time
import uuid

from fastapi import APIRouter, Depends, File, Form, HTTPException, UploadFile
from langchain_community.document_loaders import PyPDFLoader
import pypdf.errors
from sqlalchemy.orm import Session

from backend.core import (
    VECTOR_COLLECTION_NAME,
    get_llm,
    log_event,
    normalize_role,
    start_document_embedding_job,
)
from backend.core.rag import bump_vector_cache_version
from backend.db import get_db
from backend.models import User
from backend.pdf_utils import store_uploaded_pdf
from backend.services.document_runtime_cache import refresh_document_runtime_cache
from backend.services.document_service import update_embedding_result, upsert_document
from backend.services.document_ingestion_guard import (
    compute_document_hash,
    detect_duplicates,
    normalize_metadata_payload,
)
from backend.services.document_status import DOCUMENT_STATUS_INDEXING, public_document_status
from backend.services.vector_context import register_document_context

from .auth import get_current_user, resolve_portal_role
from .common import cleanup_failed_upload, document_owner_id, document_processing_role, resolve_upload_document_type, normalize_document_mode
from .query_cache import invalidate_response_caches

router = APIRouter(tags=["upload"])


@router.post("/upload")
async def upload(
    file: UploadFile = File(...),
    document_mode: str = Form(""),
    visibility: str = Form("private"),  # "private" (personal) or "company" (shared)
    idempotency_key: str = Form(""),
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    ingestion_started = time.perf_counter()
    request_id = str(idempotency_key or uuid.uuid4().hex[:12]).strip() or uuid.uuid4().hex[:12]
    try:
        from backend.core.metrics import metrics_collector
        metrics_collector.record_ingestion_attempt()
    except Exception:
        pass

    if not file.filename or not file.filename.lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Only PDF uploads are supported.")

    file_bytes = await file.read()
    if len(file_bytes) == 0:
        raise HTTPException(status_code=400, detail="Empty file uploaded.")
    if len(file_bytes) > 50 * 1024 * 1024:
        raise HTTPException(status_code=400, detail="File too large. Max 50MB.")
    if not file_bytes.startswith(b"%PDF"):
        raise HTTPException(status_code=400, detail="Invalid PDF file format.")

    user_role = normalize_role(current_user.role)
    portal_role = resolve_portal_role(current_user)

    # Normalize visibility — only admin can upload company documents
    normalized_visibility = str(visibility or "private").strip().lower()
    if normalized_visibility not in ("private", "company"):
        normalized_visibility = "private"

    if normalized_visibility == "company" and portal_role != "admin":
        raise HTTPException(
            status_code=403,
            detail="Only admins can upload company documents. Use visibility='private' for personal uploads.",
        )

    normalized_document_mode = normalize_document_mode(document_mode)
    # Derive document_type from visibility (not from document_mode inference)
    if normalized_visibility == "company":
        document_type = "policy"  # stored in Supabase, shared across org
    else:
        document_type = "user_upload"  # personal document

    normalized_metadata = normalize_metadata_payload(
        visibility=normalized_visibility,
        document_type=document_type,
        uploaded_by=current_user.id,
    )
    document_hash = compute_document_hash(file_bytes)

    duplicate_check = detect_duplicates(
        session=db,
        file_bytes=file_bytes,
        document_hash=document_hash,
        tenant_id=str(getattr(current_user, "tenant_id", None) or "default"),
        document_type=document_type,
    )
    if duplicate_check.is_duplicate:
        try:
            from backend.core.metrics import metrics_collector
            metrics_collector.record_ingestion_duplicate()
        except Exception:
            pass
        log_event(
            "upload_duplicate_rejected",
            user_id=current_user.id,
            document_hash=document_hash,
            duplicate_reason=duplicate_check.reason,
            duplicate_document_id=duplicate_check.existing_document_id,
            similarity=round(float(duplicate_check.similarity or 0.0), 4),
            idempotency_key=str(idempotency_key or "").strip(),
        )
        message = (
            "Duplicate document upload rejected."
            if not idempotency_key
            else "Duplicate document detected for idempotent upload."
        )
        raise HTTPException(
            status_code=409,
            detail={
                "message": message,
                "duplicate_reason": duplicate_check.reason,
                "existing_document_id": str(duplicate_check.existing_document_id or ""),
                "similarity": round(float(duplicate_check.similarity or 0.0), 4),
            },
        )

    try:
        stored_document = store_uploaded_pdf(file.filename, file_bytes)
    except pypdf.errors.EmptyFileError:
        raise HTTPException(status_code=400, detail="Empty PDF file.")
    except pypdf.errors.PdfReadError as exc:
        raise HTTPException(status_code=400, detail=f"Invalid PDF: {str(exc)}")
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    except Exception as exc:
        raise HTTPException(status_code=500, detail="Failed to store uploaded PDF.") from exc

    try:
        document_record = upsert_document(
            filename=stored_document["stored_filename"],
            original_filename=stored_document["original_filename"],
            url=stored_document["public_url"],
            storage_backend=stored_document["storage_backend"],
            local_source_path=stored_document["local_path"],
            embedding_status=DOCUMENT_STATUS_INDEXING,
            uploaded_by=current_user.id,
            document_type=normalized_metadata["document_type"],
            file_size=len(file_bytes),
            vector_collection=VECTOR_COLLECTION_NAME,
            document_hash=document_hash,
            tenant_id=str(getattr(current_user, "tenant_id", None) or "default"),
            request_id=request_id,
            source="upload_route",
            db=db,
        )
        update_embedding_result(
            document_record.filename,
            embedding_status=DOCUMENT_STATUS_INDEXING,
            vector_collection=VECTOR_COLLECTION_NAME,
            db=db,
        )
        db.commit()
        refresh_document_runtime_cache()
        db.refresh(document_record)
        invalidate_response_caches()
    except Exception as exc:
        db.rollback()
        cleanup_failed_upload(stored_document)
        raise HTTPException(status_code=500, detail="Failed to save uploaded document metadata.") from exc

    try:
        register_document_context(
            document_record.id,
            filename=document_record.filename,
            original_filename=document_record.original_filename,
            document_scope=document_type,
            user_id=current_user.id if document_type != "policy" else None,
        )
    except Exception:
        pass

    log_event(
        "upload_success",
        user_id=current_user.id,
        role=user_role,
        portal_role=resolve_portal_role(current_user),
        document_mode=normalized_document_mode,
        document_type=document_type,
        visibility=normalized_visibility,
        idempotency_key=str(idempotency_key or "").strip(),
        request_id=request_id,
        document_hash=document_hash,
        ingestion_latency_ms=round((time.perf_counter() - ingestion_started) * 1000, 2),
        filename=document_record.filename,
        document_id=document_record.id,
    )
    bump_vector_cache_version()
    invalidate_response_caches()
    start_document_embedding_job(
        document_record.id,
        document_owner_id(document_record, current_user.id),
        document_processing_role(document_record),
        stored_document,
        tenant_id=str(getattr(current_user, "tenant_id", None) or "default"),
        file_bytes=file_bytes,
        request_id=request_id,
        source="upload_route",
    )

    return {
        "status": "uploaded",
        "filename": file.filename,
        "stored_filename": document_record.filename,
        "document_id": str(document_record.id),
        "processing_state": "processing",
        "embedding_status": public_document_status(document_record.embedding_status),
        "chunk_count": 0,
        "file_size": len(file_bytes),
        "document_mode": normalized_document_mode,
        "document_type": document_type,
        "visibility": normalized_visibility,
        "source_type": "company" if normalized_visibility == "company" else "personal",
        "vector_collection": document_record.vector_collection or VECTOR_COLLECTION_NAME,
        "source_link": document_record.url or "",
    }


@router.post("/summarize")
async def summarize(file: UploadFile = File(...), current_user: User = Depends(get_current_user)):
    if not file.filename.lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Only PDF uploads are supported.")

    file_bytes = await file.read()
    if len(file_bytes) == 0:
        raise HTTPException(status_code=400, detail="Empty file uploaded.")
    if not file_bytes.startswith(b"%PDF"):
        raise HTTPException(status_code=400, detail="Invalid PDF file format.")

    summaries_dir = Path("temp_summaries")
    summaries_dir.mkdir(parents=True, exist_ok=True)
    temp_path = summaries_dir / file.filename
    with open(temp_path, "wb") as target:
        target.write(file_bytes)

    try:
        documents = PyPDFLoader(str(temp_path)).load()
    except pypdf.errors.EmptyFileError:
        raise HTTPException(status_code=400, detail="Empty PDF file.")
    except pypdf.errors.PdfReadError:
        raise HTTPException(status_code=400, detail="Invalid PDF format.")
    except Exception as exc:
        raise HTTPException(status_code=500, detail="Failed to parse document for summarization.") from exc

    if not documents:
        raise HTTPException(status_code=400, detail="Uploaded PDF has no readable text.")
    full_text = "\n".join(document.page_content for document in documents)
    if not full_text.strip():
        raise HTTPException(status_code=400, detail="Uploaded PDF has no readable text.")

    llm = get_llm()
    summary_prompt = (
        "Summarize the uploaded document in a clear concise way. "
        "Cover the main purpose, key points, and important details.\n\n"
        f"Document:\n{full_text[:12000]}"
    )
    response = llm.invoke(summary_prompt)
    return {"filename": file.filename, "summary": response.content if hasattr(response, "content") else str(response)}
