import logging
import threading
import time
from pathlib import Path

from dotenv import load_dotenv
from fastapi import Depends, FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from fastapi.staticfiles import StaticFiles
from langchain_community.document_loaders import PyPDFLoader
from sqlalchemy.orm import Session

from backend.core import (
    Query,
    VECTOR_COLLECTION_NAME,
    configure_rag_logging,
    document_details,
    document_details_with_options,
    embedding_model_name,
    format_answer_prompt,
    get_llm,
    get_policy_chunks,
    log_event,
    normalize_role,
    query_scope,
    response_headers,
    retrieve_documents,
    save_chat_history,
    serialize_document,
    sources_payload,
    start_document_embedding_job,
    validate_system,
    warm_runtime_dependencies,
)
from backend.db import Base, engine, ensure_policy_documents_schema, get_db
from backend.models import ChatHistory, Document, User
from backend.pdf_utils import HIGHLIGHTS_DIR, store_uploaded_pdf
from backend.routes.auth import get_current_user, router as auth_router
from backend.services.document_loader import cleanup_file
from backend.services.document_service import upsert_document, update_embedding_result
from backend.services.supabase_storage import delete_pdf
from backend.services.vector_context import register_document_context

load_dotenv()
logger = logging.getLogger(__name__)

configure_rag_logging()
ensure_policy_documents_schema()
Base.metadata.create_all(bind=engine)

app = FastAPI(title="PolicyGPT")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(auth_router)
app.mount("/highlights", StaticFiles(directory=str(HIGHLIGHTS_DIR)), name="highlights")


def _cleanup_failed_upload(stored_document: dict):
    local_path = stored_document.get("local_path")
    if local_path:
        cleanup_file(local_path)

    if stored_document.get("storage_backend") != "supabase":
        return

    stored_filename = stored_document.get("stored_filename")
    if not stored_filename:
        return

    try:
        delete_pdf(stored_filename)
    except Exception:
        logger.warning(
            "Could not remove orphaned uploaded file %s from Supabase.",
            stored_filename,
            exc_info=True,
        )


@app.on_event("startup")
def warm_runtime():
    threading.Thread(target=warm_runtime_dependencies, daemon=True).start()


@app.get("/")
def home():
    return {"status": "running"}


@app.get("/system/health")
def system_health():
    return validate_system()


@app.post("/ask")
def ask(
    data: Query,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    request_started = time.perf_counter()
    question = (data.question or "").strip()
    scope, document_id = query_scope(data)

    if not question:
        raise HTTPException(status_code=400, detail="Question is required.")

    user_role = normalize_role(current_user.role)
    log_event(
        "query_received",
        user_id=current_user.id,
        role=user_role,
        scope=scope,
        document_id=document_id,
        question=question[:200],
    )

    try:
        llm = get_llm()
        docs = retrieve_documents(
            question,
            user_role,
            scope=scope,
            document_id=document_id,
            user_id=str(current_user.id),
        )
        primary_doc = docs[0] if docs else None
        details = document_details_with_options(primary_doc, db=db, with_highlight=False)
        sources = sources_payload(docs, db=db)
        headers = response_headers(details, sources)
        log_event(
            "query_context_ready",
            user_id=current_user.id,
            scope=scope,
            document_id=document_id,
            retrieved_chunks=len(docs),
            source_count=len(sources),
        )
    except HTTPException as exc:
        log_event(
            "query_setup_failure",
            user_id=current_user.id,
            role=user_role,
            scope=scope,
            document_id=document_id,
            status_code=exc.status_code,
            detail=str(exc.detail),
        )
        raise
    except Exception as exc:
        logger.exception("Query setup failed for user %s", current_user.id)
        log_event(
            "query_setup_failure",
            user_id=current_user.id,
            role=user_role,
            scope=scope,
            document_id=document_id,
            status_code=500,
            detail=str(exc),
        )
        raise HTTPException(
            status_code=500,
            detail="Policy assistant is unavailable right now.",
        ) from exc

    if not docs:
        not_found_answer = "Not found in indexed documents."
        save_chat_history(
            db,
            current_user.id,
            question,
            not_found_answer,
            details,
        )
        return StreamingResponse(
            iter([not_found_answer]),
            media_type="text/plain",
            headers=headers,
        )

    context = "\n".join(document.page_content for document in docs)
    final_prompt = format_answer_prompt(context=context, question=question)
    log_event(
        "query_prompt_ready",
        user_id=current_user.id,
        scope=scope,
        document_id=document_id,
        retrieved_chunks_count=len(docs),
        final_context_length=len(context),
        context_sources=[document.metadata.get("source_name") or document.metadata.get("source") for document in docs],
    )

    def stream():
        answer_parts = []
        try:
            for chunk in llm.stream(final_prompt):
                if chunk.content:
                    answer_parts.append(chunk.content)
                    yield chunk.content
                    time.sleep(0.01)
            save_chat_history(
                db,
                current_user.id,
                question,
                "".join(answer_parts).strip() or "Not found in indexed documents.",
                details,
            )
            log_event(
                "query_complete",
                user_id=current_user.id,
                role=user_role,
                scope=scope,
                document_id=document_id,
                source_count=len(sources),
                answer_chars=len("".join(answer_parts).strip()),
                elapsed_ms=round((time.perf_counter() - request_started) * 1000, 2),
            )
        except Exception as exc:
            logger.exception("Query failed for user %s", current_user.id)
            log_event(
                "query_failure",
                user_id=current_user.id,
                role=user_role,
                scope=scope,
                document_id=document_id,
                error=str(exc),
            )
            failure_message = (
                "Language model unavailable right now. Retrieved sources are available, but "
                "answer generation failed."
            )
            answer_parts.append(failure_message)
            save_chat_history(
                db,
                current_user.id,
                question,
                failure_message,
                details,
            )
            yield failure_message

    return StreamingResponse(stream(), media_type="text/plain", headers=headers)


@app.post("/sources")
def sources(
    data: Query,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    question = (data.question or "").strip()
    scope, document_id = query_scope(data)

    if not question:
        raise HTTPException(status_code=400, detail="Question is required.")

    user_role = normalize_role(current_user.role)

    try:
        docs = retrieve_documents(
            question,
            user_role,
            scope=scope,
            document_id=document_id,
            user_id=str(current_user.id),
        )
        primary_doc = docs[0] if docs else None
        details = document_details(primary_doc, db=db)
        sources = sources_payload(docs, db=db)
        log_event(
            "sources_resolved",
            user_id=current_user.id,
            role=user_role,
            scope=scope,
            document_id=document_id,
            retrieved_chunks=len(docs),
            source_count=len(sources),
        )
    except HTTPException as exc:
        log_event(
            "sources_failure",
            user_id=current_user.id,
            role=user_role,
            scope=scope,
            document_id=document_id,
            status_code=exc.status_code,
            detail=str(exc.detail),
        )
        raise
    except Exception as exc:
        logger.exception("Source lookup failed for user %s", current_user.id)
        log_event(
            "sources_failure",
            user_id=current_user.id,
            role=user_role,
            scope=scope,
            document_id=document_id,
            status_code=500,
            detail=str(exc),
        )
        raise HTTPException(
            status_code=500,
            detail="Source lookup is unavailable right now.",
        ) from exc

    return {
        "sources": sources,
        "document_name": details["document_name"],
        "document_id": details["document_id"],
        "page_number": details["page_number"],
        "highlighted_pdf_path": details["highlighted_pdf_path"],
        "highlight_boxes": details["highlight_boxes"],
        "source_link": details["source_link"],
    }


@app.get("/chat-history")
def chat_history(
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    history = (
        db.query(ChatHistory)
        .filter(ChatHistory.user_id == current_user.id)
        .order_by(ChatHistory.created_at.asc())
        .all()
    )

    return {
        "history": [
            {
                "id": item.id,
                "question": item.question,
                "answer": item.answer,
                "document_name": item.document_name,
                "page_number": item.page_number,
                "created_at": item.created_at.isoformat() if item.created_at else None,
                "highlighted_pdf_path": None,
                "highlight_boxes": [],
            }
            for item in history
        ]
    }


@app.get("/documents")
def list_documents(
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    user_role = normalize_role(current_user.role)
    query = db.query(Document)

    if user_role != "management":
        query = query.filter(
            (Document.document_type == "policy")
            | (Document.uploaded_by == current_user.id)
        )

    documents = query.order_by(Document.upload_date.desc(), Document.id.desc()).all()
    return {"documents": [serialize_document(document) for document in documents]}


@app.get("/analytics/admin")
def admin_analytics(
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    if normalize_role(current_user.role) != "management":
        raise HTTPException(status_code=403, detail="Admin access required.")

    return {
        "total_users": db.query(User).count(),
        "total_documents": db.query(Document).count(),
        "total_queries": db.query(ChatHistory).count(),
    }


@app.get("/analytics/hr")
def hr_analytics(
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    if normalize_role(current_user.role) != "management":
        raise HTTPException(status_code=403, detail="HR access required.")

    active_employee_ids = {
        user_id for (user_id,) in db.query(ChatHistory.user_id).distinct().all()
    }
    document_usage_rows = (
        db.query(ChatHistory.document_name)
        .filter(ChatHistory.document_name.isnot(None))
        .all()
    )
    document_usage = {}
    for (document_name,) in document_usage_rows:
        if not document_name:
            continue
        document_usage[document_name] = document_usage.get(document_name, 0) + 1

    return {
        "active_employees": len(active_employee_ids),
        "query_frequency": db.query(ChatHistory).count(),
        "document_usage": [
            {"filename": name, "count": count}
            for name, count in sorted(document_usage.items(), key=lambda item: item[1], reverse=True)[:10]
        ],
    }


@app.post("/upload")
async def upload(
    file: UploadFile = File(...),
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
        logger.exception("Failed to store uploaded document %s", file.filename)
        raise HTTPException(status_code=500, detail="Failed to store uploaded PDF.") from exc

    user_role = normalize_role(current_user.role)
    document_type = "policy" if user_role == "management" else "user_upload"

    try:
        document_record = upsert_document(
            filename=stored_document["stored_filename"],
            original_filename=stored_document["original_filename"],
            url=stored_document["public_url"],
            storage_backend=stored_document["storage_backend"],
            local_source_path=stored_document["local_path"],
            embedding_status="pending",
            uploaded_by=current_user.id,
            document_type=document_type,
            file_size=len(file_bytes),
            vector_collection=VECTOR_COLLECTION_NAME,
            db=db,
        )

        db.commit()
        db.refresh(document_record)
    except Exception as exc:
        db.rollback()
        _cleanup_failed_upload(stored_document)
        logger.exception("Upload processing failed for %s", file.filename)
        raise HTTPException(status_code=500, detail="Failed to save uploaded document metadata.") from exc

    try:
        update_embedding_result(
            document_record.filename,
            embedding_status="processing",
            vector_collection=VECTOR_COLLECTION_NAME,
            db=db,
        )
        db.commit()
        db.refresh(document_record)
    except Exception:
        db.rollback()
        logger.warning(
            "Could not mark document %s as processing during upload.",
            document_record.filename,
            exc_info=True,
        )

    try:
        register_document_context(
            document_record.id,
            filename=document_record.filename,
            original_filename=document_record.original_filename,
            document_scope=document_type,
            user_id=current_user.id if user_role == "employee" else None,
        )
    except Exception:
        logger.warning(
            "Could not register vector context for uploaded document %s.",
            document_record.filename,
            exc_info=True,
        )

    log_event(
        "upload_success",
        user_id=current_user.id,
        role=user_role,
        filename=document_record.filename,
        document_id=document_record.id,
    )
    get_policy_chunks.cache_clear()

    start_document_embedding_job(
        document_record.id,
        current_user.id,
        user_role,
        stored_document,
    )

    return {
        "status": "uploaded",
        "filename": file.filename,
        "stored_filename": document_record.filename,
        "document_id": str(document_record.id),
        "processing_state": "processing",
        "embedding_status": "processing",
        "chunk_count": 0,
        "file_size": len(file_bytes),
        "vector_collection": document_record.vector_collection or VECTOR_COLLECTION_NAME,
        "source_link": document_record.url or "",
    }


@app.post("/summarize")
async def summarize(
    file: UploadFile = File(...),
    current_user: User = Depends(get_current_user),
):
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
    return {
        "filename": file.filename,
        "summary": response.content if hasattr(response, "content") else str(response),
    }
