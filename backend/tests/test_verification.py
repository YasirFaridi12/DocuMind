"""Test (b): quote verification rejects fabricated quotes, and locates real ones."""
from app import config, embeddings, llm_client, rag_pipeline, vector_store
from app.rag_pipeline import build_citations, locate_quote, verify_evidence

LINE_MAP = [
    {"page": 9, "line": 20, "text": "The warranty period is twelve months"},
    {"page": 10, "line": 1, "text": "from the date of purchase. Refunds are"},
    {"page": 10, "line": 2, "text": "issued within 14 days."},
]
HIT = {"filename": "policy.pdf", "text": "\n".join(e["text"] for e in LINE_MAP),
       "line_map": LINE_MAP, "score": 0.9,
       "page_start": 9, "line_start": 20, "page_end": 10, "line_end": 2}


def test_fabricated_quote_is_rejected():
    evidence = [{"source_id": "S1", "quote": "The warranty period is five years"}]
    assert verify_evidence(evidence, [HIT]) == []


def test_real_quote_is_accepted_even_with_different_case_spacing_and_quotes():
    evidence = [{"source_id": "S1", "quote": "REFUNDS   are\nissued within 14 days."}]
    assert len(verify_evidence(evidence, [HIT])) == 1


def test_curly_apostrophes_are_treated_like_straight_ones():
    line_map = [{"page": 1, "line": 1, "text": "The company's refund policy is simple"}]
    hit = {**HIT, "line_map": line_map, "text": line_map[0]["text"]}
    evidence = [{"source_id": "S1", "quote": "The company\u2019s refund policy is simple"}]
    assert len(verify_evidence(evidence, [hit])) == 1


def test_too_short_quote_is_rejected():
    assert locate_quote("the", LINE_MAP) is None


def test_wrong_source_label_is_still_verified_against_the_right_chunk():
    other = {**HIT, "line_map": [{"page": 1, "line": 1, "text": "Completely different text here"}],
             "text": "Completely different text here"}
    evidence = [{"source_id": "S1", "quote": "issued within 14 days."}]  # S1 is the wrong chunk
    verified = verify_evidence(evidence, [other, HIT])
    assert len(verified) == 1 and verified[0][1] is HIT


def test_location_across_a_page_break():
    citations = build_citations(verify_evidence(
        [{"source_id": "S1", "quote": "twelve months from the date of purchase."}], [HIT]))
    assert len(citations) == 1
    c = citations[0]
    assert (c["page"], c["line_start"], c["page_end"], c["line_end"]) == (9, 20, 10, 1)
    assert c["unit"] == "Page"


def test_location_of_single_line_quote():
    c = build_citations(verify_evidence([{"source_id": "S1", "quote": "issued within 14 days."}], [HIT]))[0]
    assert (c["page"], c["line_start"], c["page_end"], c["line_end"]) == (10, 2, 10, 2)


def test_answerable_true_with_only_fake_evidence_becomes_i_dont_know(monkeypatch):
    """The model claims an answer, but its quote is invented -> must not be shown."""
    monkeypatch.setattr(embeddings, "embed_query", lambda q: [0.0])
    monkeypatch.setattr(vector_store, "search", lambda *a, **k: [HIT])
    monkeypatch.setattr(config, "MIN_SIMILARITY", 0.1)
    monkeypatch.setattr(llm_client, "ask_llm", lambda s, u: {
        "answerable": True, "answer": "Five years.",
        "evidence": [{"source_id": "S1", "quote": "The warranty lasts five whole years"}]})
    result = rag_pipeline.ask_question("sess", "doc1", "How long is the warranty?")
    assert result["answerable"] is False
    assert result["answer"] == rag_pipeline.IDK_MESSAGE
    assert result["citations"] == []
