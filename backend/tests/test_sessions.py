"""Private sessions through the real API: isolation, refresh-safe leaving, and auto-deletion."""
import pytest
from fastapi.testclient import TestClient

from app import config, llm_client, vector_store
from app.main import app

SID_A = "visitor-A-" + "a" * 20
SID_B = "visitor-B-" + "b" * 20
A, B = {"X-Session-Id": SID_A}, {"X-Session-Id": SID_B}
TEXT = b"Annual leave is 25 days per year for full time staff.\nParking is free for employees.\n"


@pytest.fixture
def client(fake_backend, monkeypatch):
    monkeypatch.setattr(llm_client, "ask_llm", lambda s, u: {
        "answerable": True, "answer": "25 days.",
        "evidence": [{"source_id": "S1", "quote": "Annual leave is 25 days per year for full time staff."}]})
    with TestClient(app) as test_client:
        yield test_client


def upload(client, headers):
    response = client.post("/api/upload", headers=headers, files={"file": ("policy.txt", TEXT, "text/plain")})
    assert response.status_code == 200
    return response.json()["document_id"]


def test_visitors_never_see_each_others_documents(client):
    doc_id = upload(client, A)
    assert [d["document_id"] for d in client.get("/api/documents", headers=A).json()] == [doc_id]
    assert client.get("/api/documents", headers=B).json() == []  # B sees nothing

    question = {"document_id": doc_id, "question": "How many days of annual leave?"}
    assert client.post("/api/ask", headers=B, json=question).status_code == 404  # B cannot ask about it
    assert client.delete(f"/api/documents/{doc_id}", headers=B).status_code == 404  # or delete it
    assert client.post("/api/ask", headers=A, json=question).json()["answerable"] is True  # A still can


def test_requests_without_a_valid_session_are_rejected(client):
    assert client.get("/api/documents").status_code == 400
    assert client.get("/api/documents", headers={"X-Session-Id": "short"}).status_code == 400
    assert client.get("/api/documents", headers={"X-Session-Id": "bad id with spaces!!!!!"}).status_code == 400
    assert client.post("/api/session/ping").status_code == 400


def test_closing_the_tab_deletes_documents_after_the_grace_time(client, monkeypatch):
    doc_id = upload(client, A)
    upload(client, B)
    monkeypatch.setattr(config, "LEAVE_GRACE_SECONDS", -1)  # pretend the grace time has already passed
    assert client.post("/api/session/leave", json={"session_id": SID_A}).status_code == 200
    vector_store.delete_expired()  # what the background job does every minute
    assert client.get("/api/documents", headers=A).json() == []
    assert not vector_store.document_exists(SID_A, doc_id)
    assert len(client.get("/api/documents", headers=B).json()) == 1  # B is unaffected


def test_refreshing_the_page_does_not_lose_documents(client, monkeypatch):
    upload(client, A)
    monkeypatch.setattr(config, "LEAVE_GRACE_SECONDS", -1)
    client.post("/api/session/leave", json={"session_id": SID_A})  # the old page says goodbye ...
    assert len(client.get("/api/documents", headers=A).json()) == 1  # ... the new page loads the list: alive again
    vector_store.delete_expired()
    assert len(client.get("/api/documents", headers=A).json()) == 1


def test_ping_keeps_a_session_alive(client, monkeypatch):
    upload(client, A)
    monkeypatch.setattr(config, "LEAVE_GRACE_SECONDS", -1)
    client.post("/api/session/leave", json={"session_id": SID_A})
    assert client.post("/api/session/ping", headers=A).status_code == 200
    vector_store.delete_expired()
    assert len(client.get("/api/documents", headers=A).json()) == 1


def test_leave_rejects_a_garbage_id(client):
    assert client.post("/api/session/leave", json={"session_id": "no spaces allowed here!"}).status_code == 400