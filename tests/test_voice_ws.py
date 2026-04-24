from fastapi.responses import StreamingResponse

from backend.routes import voice_ws


def test_voice_ws_streams_existing_ask_output(client, employee_token, monkeypatch):
    def fake_handle_ask_request(data, request, current_user, db):
        def stream():
            yield 'event: status\ndata: {"type":"status","status":"generating","message":"Generating answer..."}\n\n'
            yield 'event: token\ndata: {"type":"token","token":"Hello "}\n\n'
            yield 'event: token\ndata: {"type":"token","token":"world"}\n\n'
            yield 'event: complete\ndata: {"type":"complete","status":"done"}\n\n'

        return StreamingResponse(stream(), media_type="text/event-stream")

    monkeypatch.setattr(voice_ws, "handle_ask_request", fake_handle_ask_request)

    with client.websocket_connect(f"/ws/voice?token={employee_token}") as websocket:
        websocket.send_json({"question": "Test question"})

        assert websocket.receive_json() == {"chunk": "Hello "}
        assert websocket.receive_json() == {"chunk": "world"}
        assert websocket.receive_json() == {"done": True}
