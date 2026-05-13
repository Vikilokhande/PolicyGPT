from pathlib import Path
import uuid

from fastapi import APIRouter, Depends, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse
from sqlalchemy.orm import Session

from backend.core import (
    VECTOR_COLLECTION_NAME,
    delete_document_everywhere,
    get_policy_chunks,
    log_event,
    serialize_document,
    start_document_embedding_job,
    start_document_reindex_job,
)
from backend.core.rag import bump_vector_cache_version
from backend.db import get_db
from backend.models import Document, User
from backend.pdf_utils import store_uploaded_pdf
from backend.services.document_loader import cleanup_file
from backend.services.document_runtime_cache import refresh_document_runtime_cache
from backend.services.document_service import update_document_record, update_embedding_result
from backend.services.document_ingestion_guard import compute_document_hash
from backend.services.document_status import DOCUMENT_STATUS_DELETED, DOCUMENT_STATUS_INDEXING, public_document_status
from backend.services.storage_adapter import delete_document_asset
from backend.services.supabase_storage import _get_client, _resolve_public_url, _resolve_signed_url
from backend.services.vector_context import register_document_context

from .auth import get_current_user, resolve_portal_role
from .common import (
    DocumentActionPayload,
    action_error,
    action_payload,
    authorized_document,
    cleanup_failed_upload,
    document_owner_id,
    document_processing_role,
)
from .query_cache import cached_poll_response, invalidate_response_caches

router = APIRouter(tags=["documents"])


def _serialize_with_source_type(document: Document) -> dict:
    """Extend the base document serialization with source_type and visibility fields."""
    data = serialize_document(document)
    is_company = (document.document_type or "") == "policy"
    data["source_type"] = "company" if is_company else "personal"
    data["visibility"] = "company" if is_company else "private"
    data.setdefault("file_url", f"/documents/{document.id}/file")
    return data


def _inline_pdf_response(file_path: str, display_name: str) -> FileResponse:
    return FileResponse(
        file_path,
        media_type="application/pdf",
        filename=display_name,
        headers={"Content-Disposition": f'inline; filename="{display_name}"'},
    )



@router.get("/documents")
def list_documents(current_user: User = Depends(get_current_user), db: Session = Depends(get_db)):
    user_role = resolve_portal_role(current_user)

    def build_documents_payload():
        query = db.query(Document)
        if user_role != "admin":
            query = query.filter((Document.document_type == "policy") | (Document.uploaded_by == current_user.id))
        documents = query.order_by(Document.upload_date.desc(), Document.id.desc()).all()
        return {"documents": [_serialize_with_source_type(document) for document in documents]}

    return cached_poll_response(endpoint="/documents", user_id=current_user.id, user_role=user_role, builder=build_documents_payload)


@router.get("/documents/company")
def list_company_documents(current_user: User = Depends(get_current_user), db: Session = Depends(get_db)):
    """Return company-wide (policy) documents. All authenticated users can list."""
    documents = (
        db.query(Document)
        .filter(Document.document_type == "policy")
        .order_by(Document.upload_date.desc(), Document.id.desc())
        .all()
    )
    return {"documents": [_serialize_with_source_type(d) for d in documents]}


@router.get("/documents/personal")
def list_personal_documents(current_user: User = Depends(get_current_user), db: Session = Depends(get_db)):
    """Return only the current user's personal (user_upload) documents."""
    documents = (
        db.query(Document)
        .filter(
            Document.document_type == "user_upload",
            Document.uploaded_by == current_user.id,
        )
        .order_by(Document.upload_date.desc(), Document.id.desc())
        .all()
    )
    return {"documents": [_serialize_with_source_type(d) for d in documents]}


@router.post("/documents/delete")
def delete_document_action(data: DocumentActionPayload | None = None, current_user: User = Depends(get_current_user), db: Session = Depends(get_db)):
    resolved_document_id = data.resolved_document_id if data else None
    if resolved_document_id is None:
        return action_error(400, "Valid document ID is required.")
    document, error = authorized_document(str(resolved_document_id), current_user, db)
    if error:
        return error

    serialized = serialize_document(document)
    try:
        delete_result = delete_document_everywhere(document.id)
        warnings = delete_result.get("warnings", []) if isinstance(delete_result, dict) else []
        invalidate_response_caches()
        serialized["embedding_status"] = public_document_status(DOCUMENT_STATUS_DELETED)
        serialized["chunk_count"] = 0
        return action_payload(
            True,
            "Document deleted successfully." if not warnings else "Document deleted with cleanup warnings.",
            document_id=str(document.id),
            document=serialized,
            warnings=warnings,
        )
    except Exception as exc:
        db.rollback()
        return action_error(500, f"Failed to delete document: {exc}")


@router.post("/documents/reindex")
def reindex_document_action(data: DocumentActionPayload | None = None, current_user: User = Depends(get_current_user), db: Session = Depends(get_db)):
    resolved_document_id = data.resolved_document_id if data else None
    if resolved_document_id is None:
        return action_error(400, "Valid document ID is required.")
    document, error = authorized_document(str(resolved_document_id), current_user, db)
    if error:
        return error

    try:
        request_id = uuid.uuid4().hex[:12]
        update_embedding_result(
            document.filename,
            embedding_status=DOCUMENT_STATUS_INDEXING,
            chunk_count=0,
            vector_collection=document.vector_collection or VECTOR_COLLECTION_NAME,
            db=db,
        )
        db.commit()
        refresh_document_runtime_cache()
        db.refresh(document)
        bump_vector_cache_version()
        invalidate_response_caches()
        start_document_reindex_job(
            document.id,
            user_id=current_user.id,
            force=True,
            request_id=request_id,
            source="document_reindex_route",
        )
        return action_payload(True, "Document reindex started successfully.", document=serialize_document(document))
    except Exception as exc:
        db.rollback()
        return action_error(500, f"Failed to start document reindex: {exc}")


@router.post("/documents/update")
async def update_document_action(
    document_id: str = Form(...),
    file: UploadFile = File(...),
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    document, error = authorized_document(document_id, current_user, db)
    if error:
        return error
    if not file.filename or not file.filename.lower().endswith(".pdf"):
        return action_error(400, "Only PDF uploads are supported.")

    file_bytes = await file.read()
    previous_document_state = {
        "filename": document.filename,
        "local_source_path": document.local_source_path,
        "storage_backend": document.storage_backend,
    }

    try:
        stored_document = store_uploaded_pdf(file.filename, file_bytes)
    except ValueError as exc:
        return action_error(400, str(exc))
    except Exception as exc:
        return action_error(500, f"Failed to store replacement PDF: {exc}")

    try:
        request_id = uuid.uuid4().hex[:12]
        document_hash = compute_document_hash(file_bytes)
        update_document_record(
            document.id,
            filename=stored_document["stored_filename"],
            original_filename=stored_document["original_filename"],
            url=stored_document["public_url"],
            storage_backend=stored_document["storage_backend"],
            local_source_path=stored_document["local_path"],
            embedding_status=DOCUMENT_STATUS_INDEXING,
            file_size=len(file_bytes),
            chunk_count=0,
            vector_collection=document.vector_collection or VECTOR_COLLECTION_NAME,
            document_hash=document_hash,
            tenant_id=str(getattr(current_user, "tenant_id", None) or "default"),
            db=db,
        )
        register_document_context(
            document.id,
            filename=stored_document["stored_filename"],
            original_filename=stored_document["original_filename"],
            document_scope=document.document_type,
            user_id=document.uploaded_by if document.document_type != "policy" else None,
        )
        db.commit()
        refresh_document_runtime_cache()
        db.refresh(document)
        bump_vector_cache_version()
        invalidate_response_caches()
    except Exception as exc:
        db.rollback()
        cleanup_failed_upload(stored_document)
        return action_error(500, f"Failed to update document metadata: {exc}")

    try:
        if previous_document_state["local_source_path"] and previous_document_state["local_source_path"] != document.local_source_path:
            cleanup_file(previous_document_state["local_source_path"])
        if previous_document_state["filename"] and previous_document_state["filename"] != document.filename:
            delete_document_asset(storage_backend=previous_document_state["storage_backend"] or "local", file_name=previous_document_state["filename"])
    except Exception:
        pass

    get_policy_chunks.cache_clear()
    start_document_embedding_job(
        document.id,
        document_owner_id(document, current_user.id),
        document_processing_role(document),
        stored_document,
        tenant_id=str(getattr(current_user, "tenant_id", None) or "default"),
        file_bytes=file_bytes,
        request_id=request_id,
        source="document_update_route",
    )
    log_event(
        "document_update_requested",
        user_id=current_user.id,
        role=resolve_portal_role(current_user),
        document_id=document.id,
        request_id=request_id,
        filename=document.filename,
        document_type=document.document_type,
    )
    return action_payload(True, "Document update started successfully.", document=serialize_document(document))


@router.get("/documents/{document_id}/file")
def serve_document_file(
    document_id: str,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    """Serve the raw PDF file for in-browser preview.

    Resolves the local file path from the document record.  Falls back to the
    Supabase URL via redirect when the local copy is missing.
    """
    document, error = authorized_document(document_id, current_user, db)
    if error:
        raise HTTPException(status_code=404, detail="Document not found.")

    # 1. Try local file first
    local_path = document.local_source_path
    if local_path:
        resolved = Path(local_path)
        if resolved.exists():
            display_name = document.original_filename or document.filename or "document.pdf"
            return _inline_pdf_response(str(resolved), display_name)

    # 2. Try temp processing dir (where uploads land)
    from backend.pdf_utils import TEMP_PROCESSING_DIR
    temp_candidate = TEMP_PROCESSING_DIR / (document.filename or "")
    if temp_candidate.exists():
        display_name = document.original_filename or document.filename or "document.pdf"
        return _inline_pdf_response(str(temp_candidate), display_name)

    # 3. Generate a signed/public storage URL from the stored filename when possible.
    if document.filename and str(document.storage_backend or "").strip().lower() == "supabase":
        try:
            client = _get_client()
            generated_url = _resolve_signed_url(client, document.filename) or _resolve_public_url(client, document.filename)
            if generated_url:
                from fastapi.responses import RedirectResponse

                log_event(
                    "PDF_PREVIEW_FALLBACK",
                    document_id=document_id,
                    filename=document.filename,
                    storage_backend=document.storage_backend,
                    strategy="generated_storage_url",
                )
                return RedirectResponse(
                    url=generated_url,
                    headers={"Content-Disposition": "inline"},
                )
        except Exception as preview_exc:
            log_event(
                "PDF_PREVIEW_FALLBACK_FAILED",
                document_id=document_id,
                filename=document.filename,
                storage_backend=document.storage_backend,
                detail=str(preview_exc),
            )

    # 4. Redirect to stored URL if available
    if document.url:
        from fastapi.responses import RedirectResponse
        return RedirectResponse(
            url=document.url,
            headers={"Content-Disposition": "inline"},
        )

    raise HTTPException(status_code=404, detail="Document file not found.")
