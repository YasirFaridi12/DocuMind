"""The Qdrant wrapper, tested against Qdrant's in-memory mode (no cloud account needed)."""
import time

from conftest import fake_vector
from qdrant_client.models import PointStruct

from app import config, vector_store

A, B = "session-A-" + "a" * 12, "session-B-" + "b" * 12  # two different visitors


def make_chunks(*texts):
    return [{"text": t, "line_map": [{"page": 1, "line": i + 1, "text": t}],
             "page_start": 1, "line_start": i + 1, "page_end": 1, "line_end": i + 1}
            for i, t in enumerate(texts)]


def add(session, doc_id, filename, *texts):
    vector_store.add_document(session, doc_id, filename, 1, make_chunks(*texts), [fake_vector(t) for t in texts])


def test_search_only_returns_chunks_of_the_chosen_document(fake_backend):
    add(A, "doc-a", "a.txt", "apples are red fruit", "bananas are yellow")
    add(A, "doc-b", "b.txt", "apples are green in this other document")
    hits = vector_store.search(A, "doc-a", fake_vector("apples"), top_k=5)
    assert hits and all(h["document_id"] == "doc-a" for h in hits)
    assert hits[0]["text"] == "apples are red fruit" and "score" in hits[0]


def test_list_exists_and_delete(fake_backend):
    add(A, "doc-a", "a.txt", "first chunk", "second chunk")
    add(A, "doc-b", "b.pdf", "only chunk")
    listed = {d["document_id"]: d for d in vector_store.list_documents(A)}
    assert set(listed) == {"doc-a", "doc-b"}  # one entry per document, not per chunk
    assert listed["doc-a"]["total_chunks"] == 2 and listed["doc-b"]["filename"] == "b.pdf"

    assert vector_store.document_exists(A, "doc-a")
    vector_store.delete_document(A, "doc-a")
    assert not vector_store.document_exists(A, "doc-a")
    assert vector_store.document_exists(A, "doc-b")  # other documents are untouched


def test_ensure_collection_is_safe_to_call_twice(fake_backend):
    vector_store.ensure_collection()
    vector_store.ensure_collection()


# ---------- privacy: visitors are completely separated ----------
def test_one_visitor_cannot_see_search_or_delete_anothers_document(fake_backend):
    add(A, "secret-doc", "secret.txt", "the launch code is 1234")
    add(B, "other-doc", "other.txt", "bananas are yellow")

    assert [d["document_id"] for d in vector_store.list_documents(B)] == ["other-doc"]
    assert vector_store.list_documents(A)[0]["document_id"] == "secret-doc"

    assert not vector_store.document_exists(B, "secret-doc")
    assert vector_store.search(B, "secret-doc", fake_vector("launch code"), 5) == []

    vector_store.delete_document(B, "secret-doc")  # B tries to delete A's document
    assert vector_store.document_exists(A, "secret-doc")  # still there


# ---------- automatic deletion ----------
def test_expired_documents_are_deleted_and_active_ones_kept(fake_backend):
    add(A, "doc-a", "a.txt", "visitor A text")
    add(B, "doc-b", "b.txt", "visitor B text")
    assert vector_store.delete_expired() == 0  # nothing has expired yet

    vector_store.schedule_session_expiry(A, grace_seconds=-1)  # A "left" and the grace time is over
    assert vector_store.delete_expired() == 1
    assert not vector_store.document_exists(A, "doc-a")
    assert vector_store.document_exists(B, "doc-b")  # B is untouched


def test_touching_a_session_rescues_it_from_deletion(fake_backend):
    add(A, "doc-a", "a.txt", "visitor A text")
    vector_store.schedule_session_expiry(A, grace_seconds=-1)  # tab closed ...
    vector_store.touch_session(A)  # ... but it was only a refresh: the reloaded page checks in again
    assert vector_store.delete_expired() == 0
    assert vector_store.document_exists(A, "doc-a")


def test_session_deadline_is_set_from_the_configured_time(fake_backend):
    add(A, "doc-a", "a.txt", "text")
    point = vector_store.get_client().scroll(config.QDRANT_COLLECTION, limit=1, with_payload=True)[0][0]
    expected = time.time() + config.SESSION_TTL_MINUTES * 60
    assert abs(point.payload["expires_at"] - expected) < 5


def test_old_points_without_a_deadline_are_cleaned_up(fake_backend):
    """Points from older versions have no session or deadline: nobody can reach them, so remove them."""
    vector_store.get_client().upsert(
        config.QDRANT_COLLECTION,
        points=[PointStruct(id=1, vector=fake_vector("legacy"), payload={"document_id": "old", "text": "legacy"})],
    )
    assert vector_store.delete_expired() == 1
