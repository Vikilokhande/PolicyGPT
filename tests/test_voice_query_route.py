import os

from fastapi import HTTPException
from fastapi.responses import StreamingResponse

from backend.routes import voice_query


def test_voice_query_transcribes_audio_and_reuses_ask_flow(client, employee_token, monkeypatch):
    captured = {}

    def fake_transcribe_audio(file_path):
        captured["audio_path"] = file_path
        return "What is the leave carry forward policy?"

    def fake_handle_ask_request(data, request, current_user, db):
        captured["question"] = data.question
        captured["mode"] = data.mode
        captured["conversation_id"] = data.conversation_id

        def stream():
            yield 'event: token\ndata: {"type":"token","token":"Employees may carry forward up to 10 days of annual leave."}\n\n'
            yield 'event: complete\ndata: {"type":"complete","done":true,"answer_payload":{"answer":"Employees may carry forward up to 10 days of annual leave.","source":{"document_name":"Leave Policy.pdf","page":2}}}\n\n'

        return StreamingResponse(stream(), media_type="text/event-stream")

    monkeypatch.setattr(voice_query, "transcribe_audio", fake_transcribe_audio)
    monkeypatch.setattr(voice_query, "handle_ask_request", fake_handle_ask_request)

    response = client.post(
        "/voice-query",
        headers={"Authorization": f"Bearer {employee_token}"},
        data={
            "mode": "company",
            "conversation_id": "voice-session-1",
            "conversation_title": "Voice Assistant",
        },
        files={"file": ("clip.webm", b"voice-bytes" * 200, "audio/webm")},
    )

    assert response.status_code == 200
    assert response.json() == {
        "transcript": "What is the leave carry forward policy?",
        "answer": "Employees may carry forward up to 10 days of annual leave.",
        "source": {
            "document_name": "Leave Policy.pdf",
            "page": 2,
        },
    }
    assert captured["question"] == "What is the leave carry forward policy?"
    assert captured["mode"] == "company"
    assert captured["conversation_id"] == "voice-session-1"
    assert not os.path.exists(captured["audio_path"])


def test_voice_query_returns_transcription_error_payload(client, employee_token, monkeypatch):
    captured = {}

    def fake_transcribe_audio(file_path):
        captured["audio_path"] = file_path
        raise HTTPException(
            status_code=503,
            detail="Voice transcription is unavailable. Install openai-whisper on the backend.",
        )

    monkeypatch.setattr(voice_query, "transcribe_audio", fake_transcribe_audio)

    response = client.post(
        "/voice-query",
        headers={"Authorization": f"Bearer {employee_token}"},
        data={
            "mode": "company",
            "conversation_id": "voice-session-2",
            "conversation_title": "Voice Assistant",
        },
        files={"file": ("clip.webm", b"voice-bytes" * 200, "audio/webm")},
    )

    assert response.status_code == 503
    assert response.json() == {
        "error": "Voice transcription is unavailable. Install openai-whisper on the backend.",
        "answer": "",
    }
    assert not os.path.exists(captured["audio_path"])


def test_voice_query_rejects_tiny_audio_payload(client, employee_token):
    response = client.post(
        "/voice-query",
        headers={"Authorization": f"Bearer {employee_token}"},
        data={
            "mode": "company",
            "conversation_id": "voice-session-3",
            "conversation_title": "Voice Assistant",
        },
        files={"file": ("clip.webm", b"tiny", "audio/webm")},
    )

    assert response.status_code == 400
    assert response.json() == {
        "error": "Audio too small or empty",
        "answer": "",
    }
