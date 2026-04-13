from pathlib import Path

from fastapi import APIRouter, Depends, File, Form, HTTPException, UploadFile
from langchain_community.document_loaders import PyPDFLoader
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
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    if not file.filename or not file.filename.lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Only PDF uploads are supported.")

    file_bytes = await file.read()
    try:
        stored_document = store_uploaded_pdf(file.filename, file_bytes)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail="Failed to store uploaded PDF.") from exc

    user_role = normalize_role(current_user.role)
    normalized_document_mode = normalize_document_mode(document_mode)
    document_type = resolve_upload_document_type(current_user, normalized_document_mode)

    try:
        document_record = upsert_document(
            filename=stored_document["stored_filename"],
            original_filename=stored_document["original_filename"],
            url=stored_document["public_url"],
            storage_backend=stored_document["storage_backend"],
            local_source_path=stored_document["local_path"],
            embedding_status=DOCUMENT_STATUS_INDEXING,
            uploaded_by=current_user.id,
            document_type=document_type,
            file_size=len(file_bytes),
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
        update_embedding_result(document_record.filename, embedding_status=DOCUMENT_STATUS_INDEXING, vector_collection=VECTOR_COLLECTION_NAME, db=db)
        db.commit()
        refresh_document_runtime_cache()
        db.refresh(document_record)
        invalidate_response_caches()
    except Exception:
        db.rollback()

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
        filename=document_record.filename,
        document_id=document_record.id,
    )
    bump_vector_cache_version()
    invalidate_response_caches()
    start_document_embedding_job(document_record.id, document_owner_id(document_record, current_user.id), document_processing_role(document_record), stored_document)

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
        "vector_collection": document_record.vector_collection or VECTOR_COLLECTION_NAME,
        "source_link": document_record.url or "",
    }


@router.post("/summarize")
async def summarize(file: UploadFile = File(...), current_user: User = Depends(get_current_user)):
    if not file.filename.lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Only PDF uploads are supported.")

    summaries_dir = Path("temp_summaries")
    summaries_dir.mkdir(parents=True, exist_ok=True)
    temp_path = summaries_dir / file.filename
    with open(temp_path, "wb") as target:
        target.write(await file.read())

    documents = PyPDFLoader(str(temp_path)).load()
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
