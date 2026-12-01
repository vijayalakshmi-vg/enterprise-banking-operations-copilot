
from fastapi.testclient import TestClient
import mainfast
import uuid
from types import SimpleNamespace

from mainfast import app

client = TestClient(app)


def test_root_endpoint():
    response = client.get("/")

    assert response.status_code == 200
    assert response.json() == {
        "message": "Banking Operations Copilot API is running"
    }


def test_health_endpoint():
    response = client.get("/health")

    assert response.status_code == 200
    assert response.json() == {
        "status": "healthy"
    }


def test_chat_missing_question():
    response = client.post(
        "/chat",
        json={"user_id": "test_user"}
    )

    assert response.status_code == 422


def test_chat_missing_user_id():
    response = client.post(
        "/chat",
        json={"question": "How do I report a lost card?"}
    )

    assert response.status_code == 422


from types import SimpleNamespace


def test_chat_success_with_mocked_agent(monkeypatch):

    class FakeRunner:

        async def run_async(self, **kwargs):
            fake_part = SimpleNamespace(
                text="Follow the approved lost card reporting procedure.",
                function_call=None,
                function_response=None
            )

            fake_event = SimpleNamespace(
                content=SimpleNamespace(parts=[fake_part]),
                is_final_response=lambda: True
            )

            yield fake_event

    # Replace the real ADK runner with our fake runner
    monkeypatch.setattr(mainfast, "runner", FakeRunner())

    response = client.post(
        "/chat",
        json={
            "user_id": "pytest_user",
            "question": "How do I report a lost bank card?",
            "session_id": "pytest_session_001"
        }
    )

    assert response.status_code == 200

    data = response.json()

    assert data["user_id"] == "pytest_user"
    assert data["session_id"] == "pytest_session_001"
    assert data["question"] == "How do I report a lost bank card?"
    assert data["answer"] == (
        "Follow the approved lost card reporting procedure."
    )


def test_chat_generates_session_id(monkeypatch):

    class FakeRunner:

        async def run_async(self, **kwargs):
            fake_part = SimpleNamespace(
                text="Mock response",
                function_call=None,
                function_response=None
            )

            fake_event = SimpleNamespace(
                content=SimpleNamespace(parts=[fake_part]),
                is_final_response=lambda: True
            )

            yield fake_event

    monkeypatch.setattr(mainfast, "runner", FakeRunner())

    response = client.post(
        "/chat",
        json={
            "user_id": "pytest_user",
            "question": "How do I report a lost card?"
        }
    )

    assert response.status_code == 200

    data = response.json()

    assert data["session_id"] is not None

    # Verify that the generated ID is a valid UUID
    uuid.UUID(data["session_id"])



def test_chat_reuses_existing_session_id(monkeypatch):

    received_session_ids = []

    class FakeRunner:

        async def run_async(self, **kwargs):

            received_session_ids.append(kwargs["session_id"])

            fake_part = SimpleNamespace(
                text="Mock response",
                function_call=None,
                function_response=None
            )

            fake_event = SimpleNamespace(
                content=SimpleNamespace(parts=[fake_part]),
                is_final_response=lambda: True
            )

            yield fake_event

    monkeypatch.setattr(mainfast, "runner", FakeRunner())

    session_id = "pytest_reuse_session_001"

    # First question
    response1 = client.post(
        "/chat",
        json={
            "user_id": "pytest_user",
            "question": "How do I report a lost card?",
            "session_id": session_id
        }
    )

    # Second question in the same session
    response2 = client.post(
        "/chat",
        json={
            "user_id": "pytest_user",
            "question": "How do I request a replacement?",
            "session_id": session_id
        }
    )

    assert response1.status_code == 200
    assert response2.status_code == 200

    assert received_session_ids == [session_id, session_id]

    assert response1.json()["session_id"] == session_id
    assert response2.json()["session_id"] == session_id
