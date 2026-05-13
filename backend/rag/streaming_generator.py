import json


def wants_sse_response(accept_header: str | None) -> bool:
    return "text/event-stream" in str(accept_header or "").lower()


def encode_sse_event(event_type: str, payload: dict | None = None) -> str:
    encoded_payload = json.dumps(payload or {}, ensure_ascii=True)
    return f"event: {event_type}\ndata: {encoded_payload}\n\n"


def _attach_question_fields(payload: dict[str, object], *, question_id: str = "", question: str = "") -> dict[str, object]:
    enriched_payload = dict(payload or {})
    if question_id:
        enriched_payload["question_id"] = str(question_id)
    if question:
        enriched_payload["question"] = str(question)
    return enriched_payload


def status_event(status: str, message: str, *, question_id: str = "", question: str = "") -> str:
    return encode_sse_event(
        "status",
        _attach_question_fields(
            {
                "type": "status",
                "status": status,
                "message": message,
            },
            question_id=question_id,
            question=question,
        ),
    )


def token_event(token: str, *, question_id: str = "", question: str = "") -> str:
    chunk = str(token or "")
    return encode_sse_event(
        "token",
        _attach_question_fields(
            {
                "type": "token",
                "token": chunk,
                "chunk": chunk,
            },
            question_id=question_id,
            question=question,
        ),
    )


def complete_event(*, answer_payload: dict | None = None, question_id: str = "", question: str = "") -> str:
    payload = {
        "type": "complete",
        "status": "done",
        "done": True,
    }
    if answer_payload is not None:
        normalized_answer_payload = dict(answer_payload)
        if question_id and not normalized_answer_payload.get("question_id"):
            normalized_answer_payload["question_id"] = str(question_id)
        if question and not normalized_answer_payload.get("question"):
            normalized_answer_payload["question"] = str(question)
        payload["answer_payload"] = normalized_answer_payload
        if normalized_answer_payload.get("answer") is not None:
            payload["answer"] = normalized_answer_payload.get("answer")
        if normalized_answer_payload.get("source") is not None:
            payload["source"] = normalized_answer_payload.get("source")
    payload = _attach_question_fields(payload, question_id=question_id, question=question)
    return encode_sse_event("complete", payload)


def error_event(message: str, *, partial_answer: str = "", question_id: str = "", question: str = "") -> str:
    return encode_sse_event(
        "error",
        _attach_question_fields(
            {
                "type": "error",
                "message": str(message or "Streaming failed."),
                "partial_answer": str(partial_answer or ""),
            },
            question_id=question_id,
            question=question,
        ),
    )
