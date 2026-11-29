"""The Qdrant wrapper, tested against Qdrant's in-memory mode (no cloud account needed)."""
from conftest import fake_vector
from app import vector_store


def make_chunks(*texts):
    return [{"text": t, "line_map": [{"page": 1, "line": i + 1, "text": t}],
             "page_start": 1, "line_start": i + 1, "page_end": 1, "line_end": i + 1}
            for i, t in enumerate(texts)]


def add(doc_id, filename, *texts):
    chunks = make_chunks(*texts)
    vector_store.add_document(doc_id, filename, 1, chunks, [fake_vector(t) for t in texts])


def test_search_only_returns_chunks_of_the_chosen_document(fake_backend):
    add("doc-a", "a.txt", "apples are red fruit", "bananas are yellow")
    add("doc-b", "b.txt", "apples are green in this other document")
    hits = vector_store.search("doc-a", fake_vector("apples"), top_k=5)
    assert hits and all(h["document_id"] == "doc-a" for h in hits)
    assert hits[0]["text"] == "apples are red fruit" and "score" in hits[0]


def test_list_exists_and_delete(fake_backend):
    add("doc-a", "a.txt", "first chunk", "second chunk")
    add("doc-b", "b.pdf", "only chunk")
    listed = {d["document_id"]: d for d in vector_store.list_documents()}
    assert set(listed) == {"doc-a", "doc-b"}  # one entry per document, not per chunk
    assert listed["doc-a"]["total_chunks"] == 2 and listed["doc-b"]["filename"] == "b.pdf"

    assert vector_store.document_exists("doc-a")
    vector_store.delete_document("doc-a")
    assert not vector_store.document_exists("doc-a")
    assert vector_store.document_exists("doc-b")  # other documents are untouched


def test_ensure_collection_is_safe_to_call_twice(fake_backend):
    vector_store.ensure_collection()
    vector_store.ensure_collection()
