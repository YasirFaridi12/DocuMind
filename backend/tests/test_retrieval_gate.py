"""Test (c): below the similarity threshold the app says "I don't know" WITHOUT calling the LLM."""
from app import config, embeddings, llm_client, rag_pipeline, vector_store

LINE_MAP = [{"page": 3, "line": 7, "text": "Invoices are payable within 30 days of receipt."}]


def make_hit(score: float) -> dict:
    return {"filename": "terms.pdf", "text": LINE_MAP[0]["text"], "line_map": LINE_MAP, "score": score,
            "page_start": 3, "line_start": 7, "page_end": 3, "line_end": 7}


def patch_pipeline(monkeypatch, score: float, llm):
    monkeypatch.setattr(embeddings, "embed_query", lambda q: [0.0])
    monkeypatch.setattr(vector_store, "search", lambda *a, **k: [make_hit(score)])
    monkeypatch.setattr(config, "MIN_SIMILARITY", 0.5)
    monkeypatch.setattr(llm_client, "ask_llm", llm)


def test_low_score_returns_i_dont_know_and_never_calls_the_llm(monkeypatch):
    def llm_must_not_be_called(system, user):
        raise AssertionError("The LLM was called even though the retrieval gate should be closed")

    patch_pipeline(monkeypatch, score=0.2, llm=llm_must_not_be_called)
    result = rag_pipeline.ask_question("sess", "doc1", "What is the capital of France?")
    assert result == {"answerable": False, "answer": rag_pipeline.IDK_MESSAGE, "citations": []}


def test_no_results_at_all_also_closes_the_gate(monkeypatch):
    patch_pipeline(monkeypatch, score=0.9, llm=lambda s, u: {})
    monkeypatch.setattr(vector_store, "search", lambda *a, **k: [])
    assert rag_pipeline.ask_question("sess", "doc1", "anything at all")["answerable"] is False


def test_high_score_calls_the_llm_and_returns_a_cited_answer(monkeypatch):
    calls = []

    def fake_llm(system, user):
        calls.append(user)
        return {"answerable": True, "answer": "Invoices are due in 30 days.",
                "evidence": [{"source_id": "S1", "quote": "Invoices are payable within 30 days of receipt."}]}

    patch_pipeline(monkeypatch, score=0.8, llm=fake_llm)
    result = rag_pipeline.ask_question("sess", "doc1", "When are invoices due?")
    assert len(calls) == 1 and "[S1]" in calls[0] and "When are invoices due?" in calls[0]
    assert result["answerable"] is True
    assert (result["citations"][0]["page"], result["citations"][0]["line_start"]) == (3, 7)


def test_model_saying_not_answerable_returns_i_dont_know(monkeypatch):
    patch_pipeline(monkeypatch, score=0.8,
                   llm=lambda s, u: {"answerable": False, "answer": "", "evidence": []})
    assert rag_pipeline.ask_question("sess", "doc1", "Something unrelated?")["answerable"] is False
