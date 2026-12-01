"""End-to-end API test (upload -> list -> ask -> delete) with a fake LLM. No network needed."""
import re

import pytest
from fastapi.testclient import TestClient

from app import llm_client
from app.main import app

TEXT = (
    "DocuMind test handbook\n"
    "The office opens at 9 am every weekday.\n"
    "Parking is free for employees who register their car.\n"
    "Annual leave is 25 days per year for full time staff.\n"
)


def fake_llm(system_prompt, user_prompt):
    """Pretend to be Groq: quote the line about leave from source S1."""
    block = re.search(r"\[S1\] \([^)]*\)\n(.*?)(?:\n\n|\Z)", user_prompt, re.DOTALL).group(1)
    quote = next(line for line in block.splitlines() if "leave" in line.lower())
    return {"answerable": True, "answer": "From the document.", "evidence": [{"source_id": "S1", "quote": quote}]}


@pytest.fixture
def client(fake_backend, monkeypatch):
    monkeypatch.setattr(llm_client, "ask_llm", fake_llm)
    with TestClient(app, headers={"X-Session-Id": "visitor-" + "x" * 24}) as test_client:
        yield test_client


def upload(client, name="handbook.txt", content=TEXT.encode()):
    return client.post("/api/upload", files={"file": (name, content, "text/plain")})


def test_full_flow(client):
    response = upload(client)
    assert response.status_code == 200
    doc = response.json()
    assert doc["filename"] == "handbook.txt" and doc["pages"] == 1 and doc["chunks"] >= 1
    assert doc["unit"] == "Section"

    assert [d["document_id"] for d in client.get("/api/documents").json()] == [doc["document_id"]]

    answer = client.post("/api/ask", json={"document_id": doc["document_id"],
                                           "question": "How many days of annual leave do staff get?"}).json()
    assert answer["answerable"] is True
    citation = answer["citations"][0]
    assert citation["page"] == 1 and citation["line_start"] == 4  # 4th non-empty line of the file
    assert "25 days" in citation["context"]

    unrelated = client.post("/api/ask", json={"document_id": doc["document_id"],
                                              "question": "zebra quantum volcano submarine?"}).json()
    assert unrelated["answerable"] is False and "I don't know" in unrelated["answer"]

    assert client.delete(f"/api/documents/{doc['document_id']}").json() == {"deleted": True}
    assert client.get("/api/documents").json() == []
    assert client.delete(f"/api/documents/{doc['document_id']}").status_code == 404


def test_upload_errors_are_clear(client):
    assert upload(client, "photo.png", b"data").status_code == 400
    assert upload(client, "empty.txt", b"").status_code == 400
    assert upload(client, "blank.txt", b"\n  \n\n").status_code == 422  # no readable text
    too_big = upload(client, "big.txt", b"a" * (21 * 1024 * 1024))
    assert too_big.status_code == 413 and "20 MB" in too_big.json()["detail"]


def test_ask_unknown_document_is_404(client):
    response = client.post("/api/ask", json={"document_id": "nope", "question": "anything here?"})
    assert response.status_code == 404


def test_health_and_homepage(client):
    health = client.get("/api/health").json()
    assert health["status"] == "ok" and health["qdrant_connected"] is True
    page = client.get("/")
    assert page.status_code == 200 and "DocuMind" in page.text
