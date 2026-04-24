import json


def wants_sse_response(accept_header: str | None) -> bool:
    return "text/event-stream" in str(accept_header or "").lower()


def encode_sse_event(event_type: str, payload: dict | None = None) -> str:
    encoded_payload = json.dumps(payload or {}, ensure_ascii=True)
    return f"event: {event_type}\ndata: {encoded_payload}\n\n"


def status_event(status: str, message: str) -> str:
    return encode_sse_event(
        "status",
        {
            "type": "status",
            "status": status,
            "message": message,
        },
    )


def token_event(token: str) -> str:
    chunk = str(token or "")
    return encode_sse_event(
        "token",
        {
            "type": "token",
            "token": chunk,
            "chunk": chunk,
        },
    )


def complete_event(*, answer_payload: dict | None = None) -> str:
    payload = {
        "type": "complete",
        "status": "done",
        "done": True,
    }
    if answer_payload is not None:
        payload["answer_payload"] = answer_payload
    return encode_sse_event("complete", payload)


def error_event(message: str, *, partial_answer: str = "") -> str:
    return encode_sse_event(
        "error",
        {
            "type": "error",
            "message": str(message or "Streaming failed."),
            "partial_answer": str(partial_answer or ""),
        },
    )
