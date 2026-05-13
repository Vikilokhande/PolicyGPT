import uuid

from backend.models import User


def test_evaluate_resolves_current_user_from_token_user_id(client, db_session, monkeypatch):
    suffix = uuid.uuid4().hex[:8]
    username = f"eval_user_{suffix}"
    password = "securepassword123"
    email = f"{username}@example.com"

    register_response = client.post(
        "/auth/register",
        json={
            "employee_id": f"EVAL{suffix}",
            "name": "Evaluate User",
            "email": email,
            "username": username,
            "password": password,
            "phone": "5550101",
        },
    )
    assert register_response.status_code == 200

    login_response = client.post(
        "/auth/login",
        json={"username": username, "password": password},
    )
    assert login_response.status_code == 200
    token = login_response.json()["token"]

    user = db_session.query(User).filter(User.email == email).first()
    user.username = f"{username}_renamed"
    db_session.commit()

    monkeypatch.setattr(
        "backend.routes.evaluate.evaluate_rag_payload",
        lambda payload: {"scores": {"rag_score": 1.0}},
    )

    response = client.post(
        "/evaluate",
        headers={"Authorization": f"Bearer {token}"},
        json={
            "question": "How do I reset my password?",
            "retrieved_chunks": [
                "Users must contact IT support to reset a forgotten password.",
            ],
            "generated_answer": "Contact IT support to reset a forgotten password.",
        },
    )

    assert response.status_code == 200
    assert response.json()["generated_answer"] == "Contact IT support to reset a forgotten password."
