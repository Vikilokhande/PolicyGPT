import json
import logging
from typing import AsyncIterator

from fastapi import APIRouter, HTTPException, Request, WebSocket, WebSocketDisconnect
from fastapi.responses import StreamingResponse

from backend.core import Query, log_event
from backend.db import SessionLocal
from backend.models import User

from .auth import read_token
from .query_handlers import handle_ask_request

logger = logging.getLogger(__name__)

router = APIRouter(tags=["voice"])


def _build_sse_request() -> Request:
    return Request(
        {
            "type": "http",
            "method": "POST",
            "path": "/ask",
            "headers": [(b"accept", b"text/event-stream")],
        }
    )


def _resolve_user(token: str, db) -> User:
    if not token:
        raise HTTPException(status_code=401, detail="Auth required")

    payload = read_token(token)
    user = None
    raw_user_id = payload.get("user_id")
    if raw_user_id not in (None, ""):
        try:
            user = db.query(User).filter(User.id == int(raw_user_id)).first()
        except (TypeError, ValueError) as exc:
            raise HTTPException(status_code=401, detail="Invalid token") from exc

    if user:
        return user

    username = payload.get("username")
    user = db.query(User).filter(User.username == username).first()

    if not user:
        raise HTTPException(status_code=401, detail="User not found")

    return user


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


async def _relay_response_to_websocket(response: StreamingResponse, websocket: WebSocket) -> None:
    buffer = ""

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
                await websocket.send_json({"chunk": str(payload.get("token") or "")})
                continue

            if payload_type == "complete":
                await websocket.send_json({"done": True})
                return

            if payload_type == "error":
                await websocket.send_json(
                    {
                        "error": str(payload.get("message") or "Voice streaming failed."),
                        "done": True,
                    }
                )
                return

    await websocket.send_json({"done": True})


def _invoke_handle_ask_request(question: str, request: Request, current_user: User):
    query = Query(question=question)
    return handle_ask_request(
        query,
        request,
        current_user,
        db_factory=SessionLocal,
    )


@router.websocket("/ws/voice")
async def voice_ws(websocket: WebSocket):
    token = websocket.query_params.get("token", "").strip()

    with SessionLocal() as auth_db:
        try:
            current_user = _resolve_user(token, auth_db)
        except HTTPException:
            await websocket.close(code=4401)
            return

        user_id = int(current_user.id or 0)
        user_role = str(getattr(current_user, "portal_role", "") or getattr(current_user, "role", "") or "")

    await websocket.accept()
    log_event("VOICE_WS_CONNECTED", user_id=user_id, role=user_role)

    try:
        while True:
            message = await websocket.receive_json()
            question = str((message or {}).get("question") or "").strip()

            if not question:
                await websocket.send_json(
                    {
                        "error": "No speech detected. Please try again.",
                        "done": True,
                    }
                )
                continue

            log_event(
                "VOICE_QUERY_RECEIVED",
                user_id=user_id,
                role=user_role,
                question=question[:200],
            )

            with SessionLocal() as db:
                try:
                    current_user = _resolve_user(token, db)
                    response = _invoke_handle_ask_request(question, _build_sse_request(), current_user)
                    log_event("VOICE_STREAM_STARTED", user_id=user_id, role=user_role)
                    await _relay_response_to_websocket(response, websocket)
                    log_event("VOICE_STREAM_COMPLETED", user_id=user_id, role=user_role)
                except WebSocketDisconnect:
                    raise
                except HTTPException as exc:
                    logger.warning(
                        "Voice WebSocket HTTP error user_id=%s question=%s detail=%s",
                        user_id,
                        question[:200],
                        exc.detail,
                    )
                    await websocket.send_json(
                        {
                            "error": str(exc.detail or "Voice request failed."),
                            "done": True,
                        }
                    )
                except Exception as exc:
                    logger.exception(
                        "Voice WebSocket request failed for user %s question=%s",
                        user_id,
                        question[:200],
                    )
                    await websocket.send_json(
                        {
                            "error": f"Voice service unavailable: {exc}",
                            "done": True,
                        }
                    )
    except WebSocketDisconnect:
        return
