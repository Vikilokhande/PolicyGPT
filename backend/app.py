import logging
import re
import threading
import time
from pathlib import Path

from dotenv import load_dotenv
from fastapi import Depends, FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from langchain_community.document_loaders import PyPDFLoader
from pydantic import BaseModel
from sqlalchemy.orm import Session

from backend.core import (
    Query,
    RETRIEVAL_EMPTY_MESSAGE,
    VECTOR_COLLECTION_NAME,
    configure_rag_logging,
    delete_document_embeddings,
    document_details,
    document_details_with_options,
    embedding_model_name,
    format_answer_prompt,
    get_llm,
    get_policy_chunks,
    log_event,
    normalize_conversation_id,
    normalize_role,
    query_scope,
    response_headers,
    retrieve_documents,
    save_chat_history,
    serialize_document,
    sources_payload,
    start_document_embedding_job,
    start_document_reindex_job,
    validate_system,
    warm_runtime_dependencies,
)
from backend.db import Base, engine, ensure_policy_documents_schema, get_db
from backend.models import ChatHistory, Document, User
from backend.pdf_utils import HIGHLIGHTS_DIR, store_uploaded_pdf
from backend.routes.auth import get_current_user, resolve_portal_role, router as auth_router
from backend.services.document_loader import cleanup_file
from backend.services.document_service import (
    delete_document_record,
    get_document_by_id,
    update_document_record,
    update_embedding_result,
    upsert_document,
)
from backend.services.supabase_storage import delete_pdf
from backend.services.vector_context import register_document_context, unregister_document_context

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


def _action_payload(success: bool, message: str, **extra):
    return {
        "success": success,
        "message": message,
        **extra,
    }


def _action_error(status_code: int, message: str, **extra):
    return JSONResponse(status_code=status_code, content=_action_payload(False, message, **extra))


class DocumentActionPayload(BaseModel):
    document_id: int | None = None
    id: int | None = None

    @property
    def resolved_document_id(self) -> int | None:
        return self.document_id if self.document_id is not None else self.id


class ChatRenamePayload(BaseModel):
    conversation_id: str
    title: str


class ChatDeletePayload(BaseModel):
    conversation_id: str


def _normalize_title(value: str) -> str:
    normalized = " ".join((value or "").split()).strip()
    return normalized[:255]


def _normalize_document_mode(value: str) -> str:
    normalized = str(value or "").strip().lower()
    return "temporary" if normalized == "temporary" else "permanent"


def _resolve_upload_document_type(current_user: User, document_mode: str) -> str:
    portal_role = resolve_portal_role(current_user)
    normalized_mode = _normalize_document_mode(document_mode)

    if portal_role == "admin":
        return "user_upload" if normalized_mode == "temporary" else "policy"

    if portal_role == "hr":
        return "user_upload"

    return "user_upload"


def _document_processing_role(document: Document) -> str:
    return "management" if (document.document_type or "policy") == "policy" else "employee"


def _document_owner_id(document: Document, fallback_user_id: int) -> int:
    return int(document.uploaded_by or fallback_user_id)


def _can_manage_document(current_user: User, document: Document) -> bool:
    if normalize_role(current_user.role) == "management":
        return True

    return document.document_type != "policy" and document.uploaded_by == current_user.id


def _authorized_document(document_id: str, current_user: User, db: Session):
    document = get_document_by_id(document_id, db=db)

    if not document:
        return None, _action_error(404, "Document not found.")

    if not _can_manage_document(current_user, document):
        return None, _action_error(403, "You do not have access to this document action.")

    return document, None


def _cleanup_document_storage(document: Document):
    local_source_path = (document.local_source_path or "").strip()

    if local_source_path:
        cleanup_file(local_source_path)

    if document.storage_backend == "supabase" and document.filename:
        delete_pdf(document.filename)


def _save_chat_history_safely(
    db: Session,
    user_id: int,
    question: str,
    answer: str,
    details,
    *,
    conversation_id: str = "",
    conversation_title: str = "",
):
    try:
        save_chat_history(
            db,
            user_id,
            question,
            answer,
            details,
            conversation_id=conversation_id,
            conversation_title=conversation_title,
        )
    except Exception:
        db.rollback()
        logger.warning(
            "Could not save chat history for user %s",
            user_id,
            exc_info=True,
        )


def _log_total_query_time(
    *,
    user_id: int,
    role: str,
    scope: str,
    document_id: str,
    request_started: float,
    result: str,
):
    payload = {
        "user_id": user_id,
        "role": role,
        "scope": scope,
        "document_id": document_id,
        "elapsed_ms": round((time.perf_counter() - request_started) * 1000, 2),
        "result": result,
    }
    log_event("TOTAL_QUERY_TIME", **payload)
    log_event("QUERY_TOTAL_TIME", **payload)


def _log_llm_time(
    *,
    user_id: int,
    role: str,
    scope: str,
    document_id: str,
    elapsed_ms: float,
    answer_chars: int,
):
    payload = {
        "user_id": user_id,
        "role": role,
        "scope": scope,
        "document_id": document_id,
        "elapsed_ms": elapsed_ms,
        "answer_chars": answer_chars,
    }
    log_event("LLM_TIME", **payload)
    log_event("LLM_TIME_MS", **payload)


def _format_context_for_llm(documents) -> str:
    context_sections = []

    for index, group in enumerate(
        _group_context_documents(documents, max_documents=4, max_chunks_per_document=4),
        start=1,
    ):
        pages = ", ".join(str(page) for page in group["pages"]) or "unknown"
        merged_content = "\n\n".join(group["chunks"]).strip()
        if not merged_content:
            continue

        context_sections.append(
            f"[{group['source_name']} - Pages {pages}]\n"
            f"Document ID: {group['document_id']}\n"
            f"Content:\n{merged_content}"
        )

    return "\n\n".join(section for section in context_sections if section.strip())


def _context_document_key(document) -> str:
    document_id = str(document.metadata.get("document_id") or "").strip()
    if document_id:
        return document_id

    source_name = document.metadata.get("source_name") or document.metadata.get("source") or "unknown-source"
    return str(source_name).strip()


def _normalize_context_text(text: str, *, limit: int = 900) -> str:
    normalized = " ".join((text or "").split()).strip()
    return normalized[:limit].rstrip()


def _group_context_documents(documents, *, max_documents: int = 1, max_chunks_per_document: int = 5):
    grouped_documents = []
    grouped_map = {}

    for document in documents or []:
        group_key = _context_document_key(document)
        group = grouped_map.get(group_key)
        if group is None:
            if len(grouped_documents) >= max_documents:
                continue

            group = {
                "document_id": str(document.metadata.get("document_id") or "").strip(),
                "source_name": document.metadata.get("source_name") or document.metadata.get("source") or "Unknown source",
                "section_title": str(
                    document.metadata.get("section_title")
                    or document.metadata.get("section")
                    or document.metadata.get("heading")
                    or ""
                ).strip(),
                "pages": [],
                "chunks": [],
                "_seen_chunks": set(),
            }
            grouped_map[group_key] = group
            grouped_documents.append(group)

        page = document.metadata.get("page")
        if isinstance(page, int):
            page_number = page + 1
            if page_number not in group["pages"]:
                group["pages"].append(page_number)

        normalized_chunk = _normalize_context_text(document.page_content or "")
        if not normalized_chunk or normalized_chunk in group["_seen_chunks"]:
            continue

        if len(group["chunks"]) >= max_chunks_per_document:
            continue

        group["_seen_chunks"].add(normalized_chunk)
        group["chunks"].append(normalized_chunk)

    for group in grouped_documents:
        group["pages"].sort()
        group.pop("_seen_chunks", None)

    return grouped_documents


def _selected_context_payload(documents):
    return [
        {
            "document_id": group["document_id"],
            "source_name": group["source_name"],
            "pages": group["pages"],
            "chunk_count": len(group["chunks"]),
        }
        for group in _group_context_documents(
            documents,
            max_documents=4,
            max_chunks_per_document=4,
        )
    ]


def _is_not_found_answer(answer_text: str) -> bool:
    normalized_answer = " ".join((answer_text or "").split()).strip().lower()
    return normalized_answer in {
        "",
        "answer not found in available documents.",
        "answer not found in available documents",
        "answer not found in indexed documents.",
        "answer not found in indexed documents",
        "not found",
        "not found.",
        "not found in available documents.",
        "not found in indexed documents.",
        "no available knowledge found.",
        "no available knowledge found for this query.",
        "no indexed knowledge found.",
        "no indexed knowledge found for this query.",
    }


def _fallback_answer_from_context(documents) -> str:
    grouped_documents = _group_context_documents(
        documents,
        max_documents=2,
        max_chunks_per_document=2,
    )
    context_summaries = []

    for group in grouped_documents:
        if not group["chunks"]:
            continue

        page_label = ", ".join(str(page) for page in group["pages"]) or "unknown"
        section_title = group.get("section_title") or ""
        section_label = f"{section_title}, " if section_title else ""
        context_summaries.append(
            f"{group['source_name']} ({section_label}pages {page_label}): {group['chunks'][0]}"
        )

    if not context_summaries:
        return (
            "Answer:\n\n"
            "Relevant indexed documents were retrieved, but the extracted context was too limited "
            "to compose a stable answer."
        )

    return "Answer:\n\n" + "\n\n".join(context_summaries)


def _support_terms(text: str) -> set[str]:
    common_terms = {
        "about",
        "after",
        "because",
        "being",
        "between",
        "document",
        "documents",
        "policy",
        "source",
        "their",
        "there",
        "these",
        "this",
        "what",
        "when",
        "where",
        "which",
        "with",
        "would",
    }
    return {
        term
        for term in re.findall(r"[a-z0-9]+", (text or "").lower())
        if len(term) > 3 and term not in common_terms
    }


def _answer_supported_by_context(answer_text: str, question: str, context: str) -> bool:
    answer_terms = _support_terms(answer_text)
    context_terms = _support_terms(context)
    question_terms = _support_terms(question)

    if not answer_terms or not context_terms:
        return False

    answer_overlap = answer_terms & context_terms
    topic_overlap = question_terms & context_terms if question_terms else set()
    required_answer_overlap = min(3, max(1, len(answer_terms) // 5))
    if not (len(answer_overlap) >= required_answer_overlap and (not question_terms or bool(topic_overlap))):
        return False

    question_needs_number = bool(re.search(r"\b(how many|count|days|accrual|accrued|number)\b", (question or "").lower()))
    context_numbers = set(re.findall(r"\b\d+(?:\.\d+)?\b", context or ""))
    if question_needs_number and context_numbers:
        answer_numbers = set(re.findall(r"\b\d+(?:\.\d+)?\b", answer_text or ""))
        if not answer_numbers or not (answer_numbers & context_numbers):
            return False

    return True


def _invoke_grounded_retry(llm, question: str, documents):
    retry_context = _format_context_for_llm(documents)
    retry_prompt = format_answer_prompt(context=retry_context, question=question)
    retry_response = llm.invoke(retry_prompt)
    return retry_response.content if hasattr(retry_response, "content") else str(retry_response)


def _source_groups_for_answer(documents, answer_text: str, *, max_sources: int = 4):
    answer_terms = _support_terms(answer_text)
    selected_groups = []

    for group in _group_context_documents(documents, max_documents=max_sources, max_chunks_per_document=1):
        group_terms = _support_terms(" ".join(group.get("chunks") or []))
        if not answer_terms or (answer_terms & group_terms):
            selected_groups.append(group)

    if selected_groups:
        return selected_groups[:max_sources]

    return _group_context_documents(documents, max_documents=max_sources, max_chunks_per_document=1)


def _format_answer_sources(documents, answer_text: str, *, max_sources: int = 4) -> str:
    lines = []

    for group in _source_groups_for_answer(documents, answer_text, max_sources=max_sources):
        page_label = ", ".join(str(page) for page in group["pages"]) or "unknown"
        lines.append(f"{group['source_name']} - Page {page_label}")

    if not lines:
        return ""

    return "Sources:\n\n" + "\n".join(lines)


def _finalize_answer(answer_text: str, docs, question: str, context: str) -> tuple[str, str]:
    normalized_answer = " ".join((answer_text or "").split()).strip()

    if _is_not_found_answer(normalized_answer):
        fallback_answer = _fallback_answer_from_context(docs)
        source_block = _format_answer_sources(docs, "")
        if source_block and "Sources:" not in fallback_answer:
            return f"{fallback_answer}\n\n{source_block}", "context-fallback-not-found"
        return fallback_answer, "context-fallback-not-found"

    if not _answer_supported_by_context(normalized_answer, question, context):
        fallback_answer = _fallback_answer_from_context(docs)
        source_block = _format_answer_sources(docs, normalized_answer)
        if source_block and "Sources:" not in fallback_answer:
            return f"{fallback_answer}\n\n{source_block}", "context-fallback-unsupported"
        return fallback_answer, "context-fallback-unsupported"

    source_block = _format_answer_sources(docs, normalized_answer)
    if source_block:
        return f"Answer:\n\n{normalized_answer}\n\n{source_block}", "grounded-answer"

    return f"Answer:\n\n{normalized_answer}", "grounded-answer"


def _answer_decision_reason(answer_text: str) -> str:
    normalized_answer = " ".join((answer_text or "").split()).strip().lower()

    if normalized_answer in {
        "answer not found in available documents.",
        "not found in available documents.",
        "not found in indexed documents.",
        "no indexed knowledge found.",
    }:
        return "context-insufficient"

    return "grounded-answer"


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
    log_event(
        "QUERY_START",
        user_id=current_user.id,
        role=user_role,
        scope=scope,
        document_id=document_id,
        question=question[:200],
    )

    llm = None
    docs = []
    details = document_details_with_options(None, db=db, with_highlight=False)
    sources = []
    headers = response_headers(details, sources)
    retrieval_error = None
    retrieval_elapsed_ms = 0.0

    try:
        retrieval_started = time.perf_counter()
        docs = retrieve_documents(
            question,
            user_role,
            scope=scope,
            document_id=document_id,
            user_id=str(current_user.id),
        )
        retrieval_elapsed_ms = round((time.perf_counter() - retrieval_started) * 1000, 2)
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
        retrieval_error = exc
        retrieval_elapsed_ms = round((time.perf_counter() - retrieval_started) * 1000, 2)
        log_event(
            "query_setup_failure",
            user_id=current_user.id,
            role=user_role,
            scope=scope,
            document_id=document_id,
            status_code=exc.status_code,
            detail=str(exc.detail),
        )
    except Exception as exc:
        retrieval_error = exc
        retrieval_elapsed_ms = round((time.perf_counter() - retrieval_started) * 1000, 2)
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

    log_event(
        "RETRIEVAL_TIME_MS",
        user_id=current_user.id,
        role=user_role,
        scope=scope,
        document_id=document_id,
        elapsed_ms=retrieval_elapsed_ms,
        retrieved_chunks=len(docs),
        retrieval_error=str(getattr(retrieval_error, "detail", retrieval_error) or ""),
    )

    if retrieval_error and not docs:
        fallback_answer = RETRIEVAL_EMPTY_MESSAGE
        log_event(
            "ANSWER_DECISION",
            user_id=current_user.id,
            role=user_role,
            scope=scope,
            document_id=document_id,
            retrieved_chunks=0,
            reason="retrieval-error-no-context",
        )
        _save_chat_history_safely(
            db,
            current_user.id,
            question,
            fallback_answer,
            details,
            conversation_id=data.conversation_id,
            conversation_title=data.conversation_title,
        )
        _log_total_query_time(
            user_id=current_user.id,
            role=user_role,
            scope=scope,
            document_id=document_id,
            request_started=request_started,
            result="retrieval-empty-after-error",
        )
        return StreamingResponse(
            iter([fallback_answer]),
            media_type="text/plain",
            headers=headers,
        )

    if not docs:
        not_found_answer = RETRIEVAL_EMPTY_MESSAGE
        log_event(
            "ANSWER_DECISION",
            user_id=current_user.id,
            role=user_role,
            scope=scope,
            document_id=document_id,
            retrieved_chunks=0,
            reason="no-retrieved-chunks",
        )
        _save_chat_history_safely(
            db,
            current_user.id,
            question,
            not_found_answer,
            details,
            conversation_id=data.conversation_id,
            conversation_title=data.conversation_title,
        )
        _log_total_query_time(
            user_id=current_user.id,
            role=user_role,
            scope=scope,
            document_id=document_id,
            request_started=request_started,
            result="retrieval-empty",
        )
        return StreamingResponse(
            iter([not_found_answer]),
            media_type="text/plain",
            headers=headers,
        )

    llm_error = None
    try:
        llm = get_llm()
    except HTTPException as exc:
        llm_error = exc
        log_event(
            "query_llm_unavailable",
            user_id=current_user.id,
            role=user_role,
            scope=scope,
            document_id=document_id,
            status_code=exc.status_code,
            detail=str(exc.detail),
        )
    except Exception as exc:
        llm_error = exc
        logger.exception("Language model setup failed for user %s", current_user.id)
        log_event(
            "query_llm_unavailable",
            user_id=current_user.id,
            role=user_role,
            scope=scope,
            document_id=document_id,
            status_code=500,
            detail=str(exc),
        )

    if llm_error or llm is None:
        failure_message = _fallback_answer_from_context(docs)
        source_block = _format_answer_sources(docs, "")
        if source_block and "Sources:" not in failure_message:
            failure_message = f"{failure_message}\n\n{source_block}"
        log_event(
            "ANSWER_DECISION",
            user_id=current_user.id,
            role=user_role,
            scope=scope,
            document_id=document_id,
            retrieved_chunks=len(docs),
            reason="llm-unavailable-with-context",
        )
        _save_chat_history_safely(
            db,
            current_user.id,
            question,
            failure_message,
            details,
            conversation_id=data.conversation_id,
            conversation_title=data.conversation_title,
        )
        _log_total_query_time(
            user_id=current_user.id,
            role=user_role,
            scope=scope,
            document_id=document_id,
            request_started=request_started,
            result="llm-unavailable",
        )
        return StreamingResponse(
            iter([failure_message]),
            media_type="text/plain",
            headers=headers,
        )

    context = _format_context_for_llm(docs)
    final_prompt = format_answer_prompt(context=context, question=question)
    log_event(
        "CONTEXT_SELECTED",
        user_id=current_user.id,
        role=user_role,
        scope=scope,
        document_id=document_id,
        selected_context=_selected_context_payload(docs),
    )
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
        llm_started = time.perf_counter()
        try:
            for chunk in llm.stream(final_prompt):
                if chunk.content:
                    answer_parts.append(chunk.content)
            llm_elapsed_ms = round((time.perf_counter() - llm_started) * 1000, 2)
            raw_answer_text = "".join(answer_parts).strip()
            final_streamed_text, answer_reason = _finalize_answer(raw_answer_text, docs, question, context)
            yield final_streamed_text
            log_event(
                "ANSWER_DECISION",
                user_id=current_user.id,
                role=user_role,
                scope=scope,
                document_id=document_id,
                retrieved_chunks=len(docs),
                reason=answer_reason,
                answer_preview=final_streamed_text[:200],
            )
            log_event(
                "ANSWER_SOURCE",
                user_id=current_user.id,
                role=user_role,
                scope=scope,
                document_id=document_id,
                sources=_selected_context_payload(docs),
            )
            _save_chat_history_safely(
                db,
                current_user.id,
                question,
                final_streamed_text,
                details,
                conversation_id=data.conversation_id,
                conversation_title=data.conversation_title,
            )
            _log_llm_time(
                user_id=current_user.id,
                role=user_role,
                scope=scope,
                document_id=document_id,
                elapsed_ms=llm_elapsed_ms,
                answer_chars=len(final_streamed_text),
            )
            _log_total_query_time(
                user_id=current_user.id,
                role=user_role,
                scope=scope,
                document_id=document_id,
                request_started=request_started,
                result="success",
            )
            log_event(
                "query_complete",
                user_id=current_user.id,
                role=user_role,
                scope=scope,
                document_id=document_id,
                source_count=len(sources),
                answer_chars=len(final_streamed_text),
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
            failure_message = _fallback_answer_from_context(docs)
            source_block = _format_answer_sources(docs, "")
            if source_block and "Sources:" not in failure_message:
                failure_message = f"{failure_message}\n\n{source_block}"
            answer_parts.append(failure_message)
            log_event(
                "ANSWER_DECISION",
                user_id=current_user.id,
                role=user_role,
                scope=scope,
                document_id=document_id,
                retrieved_chunks=len(docs),
                reason="llm-stream-failure-with-context",
            )
            _save_chat_history_safely(
                db,
                current_user.id,
                question,
                failure_message,
                details,
                conversation_id=data.conversation_id,
                conversation_title=data.conversation_title,
            )
            _log_total_query_time(
                user_id=current_user.id,
                role=user_role,
                scope=scope,
                document_id=document_id,
                request_started=request_started,
                result="llm-failure",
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
        details = document_details(None, db=db)
        sources = []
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
        details = document_details(None, db=db)
        sources = []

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
    query = db.query(ChatHistory)

    if resolve_portal_role(current_user) != "admin":
        query = query.filter(ChatHistory.user_id == current_user.id)

    history = query.order_by(ChatHistory.created_at.asc(), ChatHistory.id.asc()).all()

    return {
        "history": [
            {
                "id": item.id,
                "conversation_id": normalize_conversation_id(item.conversation_id) or f"legacy:{item.id}",
                "conversation_title": item.conversation_title or item.question,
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


@app.post("/chat-history/rename")
def rename_chat_history(
    data: ChatRenamePayload,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    conversation_id = normalize_conversation_id(data.conversation_id)
    title = _normalize_title(data.title)

    if not conversation_id:
        return _action_error(400, "Conversation ID is required.")

    if not title:
        return _action_error(400, "Conversation title is required.")

    query = db.query(ChatHistory).filter(ChatHistory.conversation_id == conversation_id)

    if resolve_portal_role(current_user) != "admin":
        query = query.filter(ChatHistory.user_id == current_user.id)

    updated_rows = query.update({"conversation_title": title}, synchronize_session=False)

    if not updated_rows:
        return _action_error(404, "Conversation not found.")

    db.commit()
    log_event(
        "chat_history_renamed",
        user_id=current_user.id,
        conversation_id=conversation_id,
        updated_rows=updated_rows,
    )
    return _action_payload(True, "Conversation renamed successfully.", conversation_id=conversation_id, title=title)


@app.post("/chat-history/delete")
def delete_chat_history(
    data: ChatDeletePayload,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    conversation_id = normalize_conversation_id(data.conversation_id)

    if not conversation_id:
        return _action_error(400, "Conversation ID is required.")

    query = db.query(ChatHistory).filter(ChatHistory.conversation_id == conversation_id)

    if resolve_portal_role(current_user) != "admin":
        query = query.filter(ChatHistory.user_id == current_user.id)

    deleted_rows = query.delete(synchronize_session=False)

    if not deleted_rows:
        return _action_error(404, "Conversation not found.")

    db.commit()
    log_event(
        "chat_history_deleted",
        user_id=current_user.id,
        conversation_id=conversation_id,
        deleted_rows=deleted_rows,
    )
    return _action_payload(True, "Conversation deleted successfully.", conversation_id=conversation_id, deleted_rows=deleted_rows)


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


@app.post("/documents/delete")
def delete_document_action(
    data: DocumentActionPayload | None = None,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    logger.info(
        "Delete document payload received: %s",
        {
            "document_id": getattr(data, "document_id", None),
            "id": getattr(data, "id", None),
        },
    )

    resolved_document_id = data.resolved_document_id if data else None

    if resolved_document_id is None:
        return _action_error(400, "Document ID is required.")

    document, error = _authorized_document(str(resolved_document_id), current_user, db)

    if error:
        return error

    serialized = serialize_document(document)

    try:
        _cleanup_document_storage(document)
        delete_document_embeddings(document.id)
        unregister_document_context(document.id)
        delete_document_record(document.id, db=db)
        db.commit()
        get_policy_chunks.cache_clear()
        log_event(
            "document_deleted",
            user_id=current_user.id,
            role=resolve_portal_role(current_user),
            document_id=document.id,
            filename=document.filename,
            document_type=document.document_type,
            cleanup_warnings=[],
        )
        return _action_payload(
            True,
            "Document deleted successfully.",
            document_id=str(document.id),
            document=serialized,
            warnings=[],
        )
    except Exception as exc:
        db.rollback()
        logger.exception("Document delete failed for %s", resolved_document_id)
        return _action_error(500, f"Failed to delete document: {exc}")


@app.post("/documents/reindex")
def reindex_document_action(
    data: DocumentActionPayload | None = None,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    resolved_document_id = data.resolved_document_id if data else None

    if resolved_document_id is None:
        return _action_error(400, "Document ID is required.")

    document, error = _authorized_document(str(resolved_document_id), current_user, db)

    if error:
        return error

    try:
        update_embedding_result(
            document.filename,
            embedding_status="processing",
            chunk_count=0,
            vector_collection=document.vector_collection or VECTOR_COLLECTION_NAME,
            db=db,
        )
        db.commit()
        db.refresh(document)
        get_policy_chunks.cache_clear()
        start_document_reindex_job(
            document.id,
            user_id=current_user.id,
        )
        log_event(
            "document_reindex_requested",
            user_id=current_user.id,
            role=resolve_portal_role(current_user),
            document_id=document.id,
            filename=document.filename,
            document_type=document.document_type,
        )
        return _action_payload(
            True,
            "Document reindex started successfully.",
            document=serialize_document(document),
        )
    except Exception as exc:
        db.rollback()
        logger.exception("Document reindex failed for %s", resolved_document_id)
        return _action_error(500, f"Failed to start document reindex: {exc}")


@app.post("/documents/update")
async def update_document_action(
    document_id: str = Form(...),
    file: UploadFile = File(...),
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    document, error = _authorized_document(document_id, current_user, db)

    if error:
        return error

    if not file.filename or not file.filename.lower().endswith(".pdf"):
        return _action_error(400, "Only PDF uploads are supported.")

    file_bytes = await file.read()

    previous_document_state = {
        "filename": document.filename,
        "local_source_path": document.local_source_path,
        "storage_backend": document.storage_backend,
    }

    try:
        stored_document = store_uploaded_pdf(file.filename, file_bytes)
    except ValueError as exc:
        return _action_error(400, str(exc))
    except Exception as exc:
        logger.exception("Document update upload failed for %s", document_id)
        return _action_error(500, f"Failed to store replacement PDF: {exc}")

    try:
        update_document_record(
            document.id,
            filename=stored_document["stored_filename"],
            original_filename=stored_document["original_filename"],
            url=stored_document["public_url"],
            storage_backend=stored_document["storage_backend"],
            local_source_path=stored_document["local_path"],
            embedding_status="processing",
            file_size=len(file_bytes),
            chunk_count=0,
            vector_collection=document.vector_collection or VECTOR_COLLECTION_NAME,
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
        db.refresh(document)
    except Exception as exc:
        db.rollback()
        _cleanup_failed_upload(stored_document)
        logger.exception("Document metadata update failed for %s", document_id)
        return _action_error(500, f"Failed to update document metadata: {exc}")

    try:
        if previous_document_state["local_source_path"] and previous_document_state["local_source_path"] != document.local_source_path:
            cleanup_file(previous_document_state["local_source_path"])

        if (
            previous_document_state["storage_backend"] == "supabase"
            and previous_document_state["filename"]
            and previous_document_state["filename"] != document.filename
        ):
            delete_pdf(previous_document_state["filename"])
    except Exception:
        logger.warning("Old document cleanup failed after updating document %s", document.id, exc_info=True)

    get_policy_chunks.cache_clear()
    start_document_embedding_job(
        document.id,
        _document_owner_id(document, current_user.id),
        _document_processing_role(document),
        stored_document,
    )
    log_event(
        "document_update_requested",
        user_id=current_user.id,
        role=resolve_portal_role(current_user),
        document_id=document.id,
        filename=document.filename,
        document_type=document.document_type,
    )
    return _action_payload(
        True,
        "Document update started successfully.",
        document=serialize_document(document),
    )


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
        logger.exception("Failed to store uploaded document %s", file.filename)
        raise HTTPException(status_code=500, detail="Failed to store uploaded PDF.") from exc

    user_role = normalize_role(current_user.role)
    normalized_document_mode = _normalize_document_mode(document_mode)
    document_type = _resolve_upload_document_type(current_user, normalized_document_mode)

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
            user_id=current_user.id if document_type != "policy" else None,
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
        portal_role=resolve_portal_role(current_user),
        document_mode=normalized_document_mode,
        document_type=document_type,
        filename=document_record.filename,
        document_id=document_record.id,
    )
    get_policy_chunks.cache_clear()

    start_document_embedding_job(
        document_record.id,
        _document_owner_id(document_record, current_user.id),
        _document_processing_role(document_record),
        stored_document,
        rollback_metadata_on_failure=True,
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
        "document_mode": normalized_document_mode,
        "document_type": document_type,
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
