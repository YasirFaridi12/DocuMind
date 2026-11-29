"""Test (a): the chunker keeps correct page and line numbers."""
from app.chunker import chunk_pages

PAGES = [
    [f"Page one line number {n} with some filler words" for n in range(1, 9)],
    [f"Page two line number {n} with some filler words" for n in range(1, 7)],
]


def test_every_line_keeps_its_page_and_line_number():
    chunks = chunk_pages(PAGES, chunk_size=150)
    assert len(chunks) > 1
    for chunk in chunks:
        for entry in chunk["line_map"]:
            # the text stored in the map must be the original line at that page/line
            assert PAGES[entry["page"] - 1][entry["line"] - 1] == entry["text"]


def test_chunk_metadata_matches_first_and_last_line():
    for chunk in chunk_pages(PAGES, chunk_size=150):
        first, last = chunk["line_map"][0], chunk["line_map"][-1]
        assert (chunk["page_start"], chunk["line_start"]) == (first["page"], first["line"])
        assert (chunk["page_end"], chunk["line_end"]) == (last["page"], last["line"])
        assert chunk["text"] == "\n".join(e["text"] for e in chunk["line_map"])


def test_all_lines_are_covered_and_chunks_overlap():
    chunks = chunk_pages(PAGES, chunk_size=150)
    covered = {(e["page"], e["line"]) for c in chunks for e in c["line_map"]}
    assert covered == {(p, l) for p, lines in enumerate(PAGES, 1) for l in range(1, len(lines) + 1)}
    first_end = (chunks[0]["page_end"], chunks[0]["line_end"])
    second_start = (chunks[1]["page_start"], chunks[1]["line_start"])
    assert second_start <= first_end  # the overlap


def test_a_chunk_can_span_two_pages():
    chunks = chunk_pages(PAGES, chunk_size=400)
    assert any(c["page_start"] != c["page_end"] for c in chunks)


def test_very_long_line_is_kept_whole_and_loop_ends():
    chunks = chunk_pages([["x" * 5000, "short line here"]], chunk_size=800)
    assert chunks[0]["line_map"][0]["text"] == "x" * 5000
    assert len(chunks) == 2
