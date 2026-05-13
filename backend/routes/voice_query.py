from __future__ import annotations

import json
import inspect
import logging
import os
import tempfile
from typing import AsyncIterator

from fastapi import APIRouter, Depends, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import JSONResponse, StreamingResponse
from starlette.concurrency import run_in_threadpool
from sqlalchemy.orm import Session

from backend.core import Query, log_event
from backend.db import get_db
from backend.models import User
from backend.services.voice_transcription import transcribe_audio

from .auth import get_current_user
from .query_handlers import handle_ask_request

logger = logging.getLogger(__name__)

router = APIRouter(tags=["voice"])
MIN_AUDIO_BYTES = 1000


def _build_sse_request() -> Request:
    return Request(
        {
            "type": "http",
            "method": "POST",
            "path": "/ask",
            "headers": [(b"accept", b"text/event-stream")],
        }
    )


async def _read_uploaded_audio(file: UploadFile | None) -> tuple[str, bytes]:
    if file is None:
        raise HTTPException(status_code=400, detail="No file uploaded")

    filename = str(file.filename or "").strip()
    if not filename:
        raise HTTPException(status_code=400, detail="Invalid file")

    try:
        contents = await file.read()
    except Exception as exc:
        raise HTTPException(status_code=400, detail="File processing failed") from exc

    if not contents or len(contents) < MIN_AUDIO_BYTES:
        raise HTTPException(status_code=400, detail="Audio too small or empty")

    return filename, contents


def _save_temp_audio(filename: str, contents: bytes) -> str:
    suffix = os.path.splitext(filename)[1] or ".webm"
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as temp_file:
        temp_file.write(contents)
        return temp_file.name


def _decode_sse_block(raw_block: str) -> dict:
    event_name = "message"
    data_lines = []

    for line in raw_block.splitlines():
        if line.startswith("event:"):
            event_name = line.split(":", 1)[1].strip()
            continue

        if line.startswith("data:"):
            data_lines.append(line.split(":", 1)[1].lstrip())

    payload = {}
    raw_payload = "\n".join(data_lines).strip()
    if raw_payload:
        try:
            payload = json.loads(raw_payload)
        except json.JSONDecodeError:
            payload = {"type": event_name, "raw": raw_payload}

    if "type" not in payload:
        payload["type"] = event_name

    return payload


async def _response_chunks(response: StreamingResponse) -> AsyncIterator[str]:
    iterator = response.body_iterator

    if hasattr(iterator, "__aiter__"):
        async for chunk in iterator:
            yield chunk.decode("utf-8") if isinstance(chunk, bytes) else str(chunk)
        return

    for chunk in iterator:
        yield chunk.decode("utf-8") if isinstance(chunk, bytes) else str(chunk)


async def _collect_voice_answer(response: StreamingResponse) -> dict[str, object]:
    buffer = ""
    answer_text = ""

    async for chunk in _response_chunks(response):
        buffer += chunk.replace("\r\n", "\n")

        while "\n\n" in buffer:
            raw_block, buffer = buffer.split("\n\n", 1)
            normalized_block = raw_block.strip()

            if not normalized_block:
                continue

            payload = _decode_sse_block(normalized_block)
            payload_type = str(payload.get("type") or "").lower()

            if payload_type == "token":
                answer_text += str(payload.get("chunk") or payload.get("token") or "")
                continue

            if payload_type == "complete":
                answer_payload = dict(payload.get("answer_payload") or {})
                normalized_answer = str(answer_payload.get("answer") or "").strip() or answer_text.strip()
                if not normalized_answer:
                    raise HTTPException(status_code=502, detail="Voice request completed without an answer.")
                return {
                    "answer": normalized_answer,
                    "source": answer_payload.get("source"),
                }

            if payload_type == "error":
                raise HTTPException(
                    status_code=502,
                    detail=str(payload.get("message") or "Voice request failed."),
                )

    normalized_answer = answer_text.strip()
    if not normalized_answer:
        raise HTTPException(status_code=502, detail="Voice request completed without an answer.")
    return {
        "answer": normalized_answer,
        "source": None,
    }


def _invoke_handle_ask_request(question: str, *, scope: str, mode: str, conversation_id: str, conversation_title: str, current_user: User):
    query = Query(
        question=question,
        scope=scope,
        mode=mode,
        conversation_id=conversation_id,
        conversation_title=conversation_title,
    )
    try:
        signature = inspect.signature(handle_ask_request)
    except (TypeError, ValueError):
        signature = None

    if signature is not None and "db_factory" in signature.parameters:
        parameter = signature.parameters["db_factory"]
        if parameter.kind in {
            inspect.Parameter.POSITIONAL_OR_KEYWORD,
            inspect.Parameter.KEYWORD_ONLY,
        }:
            return handle_ask_request(
                query,
                _build_sse_request(),
                current_user,
                db_factory=get_db_session_factory(),
            )

    logger.warning("VOICE_QUERY_HANDLER_SIGNATURE_FALLBACK transcript=%s", question[:200])
    return handle_ask_request(query, _build_sse_request(), current_user, get_db_session_factory())


def get_db_session_factory():
    from backend.db import SessionLocal

    return SessionLocal


@router.post("/voice-query")
async def voice_query(
    file: UploadFile | None = File(default=None),
    scope: str = Form("company"),
    mode: str = Form(""),
    conversation_id: str = Form(""),
    conversation_title: str = Form("Voice Assistant"),
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    audio_path = ""

    try:
        filename, contents = await _read_uploaded_audio(file)
        audio_path = await run_in_threadpool(_save_temp_audio, filename, contents)
    except HTTPException as exc:
        return JSONResponse(
            status_code=exc.status_code,
            content={
                "error": str(exc.detail or "File processing failed"),
                "answer": "",
            },
        )

    try:
        try:
            transcript = await run_in_threadpool(transcribe_audio, audio_path)
        except HTTPException as exc:
            return JSONResponse(
                status_code=exc.status_code,
                content={
                    "error": str(exc.detail or "Transcription failed"),
                    "answer": "",
                },
            )

        if not transcript:
            return JSONResponse(
                status_code=400,
                content={
                    "error": "No speech detected",
                    "answer": "",
                },
            )

        response = _invoke_handle_ask_request(
            transcript,
            scope=scope,
            mode=mode,
            conversation_id=conversation_id,
            conversation_title=conversation_title,
            current_user=current_user,
        )
        result = await _collect_voice_answer(response)

        log_event(
            "VOICE_QUERY_COMPLETED",
            user_id=current_user.id,
            scope=(mode or scope or "company"),
            transcript=transcript[:200],
        )

        return {
            "transcript": transcript,
            "answer": result["answer"],
            "source": result.get("source"),
        }
    finally:
        if audio_path:
            try:
                os.unlink(audio_path)
            except OSError:
                logger.warning("Unable to remove temporary voice file %s", audio_path)
