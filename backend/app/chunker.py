"""
chunker.py - cuts a document into overlapping chunks while remembering, for every
line, which page and line number it came from (the "line map").

Why keep a line map? When the LLM quotes a sentence later, we search for that
sentence inside the line map to find the exact page and line to cite.
"""


def _flatten(pages: list[list[str]]) -> list[dict]:
    """Turn pages of lines into one flat list: {page, line, text} (both 1-based)."""
    entries = []
    for page_number, lines in enumerate(pages, start=1):
        for line_number, text in enumerate(lines, start=1):
            entries.append({"page": page_number, "line": line_number, "text": text})
    return entries


def _make_chunk(entries: list[dict]) -> dict:
    """Build one chunk dict from a run of consecutive lines."""
    return {
        "text": "\n".join(entry["text"] for entry in entries),
        "line_map": entries,
        "page_start": entries[0]["page"],
        "line_start": entries[0]["line"],
        "page_end": entries[-1]["page"],
        "line_end": entries[-1]["line"],
    }


def chunk_pages(pages: list[list[str]], chunk_size: int = 800, overlap_ratio: float = 0.15) -> list[dict]:
    """
    Group consecutive lines into chunks of about `chunk_size` characters.
    The next chunk starts a few lines back so a sentence cut at a boundary still
    appears whole in at least one chunk (the overlap). A chunk may span pages.
    A single line longer than chunk_size becomes its own chunk (never split),
    so line numbers always stay exact.
    """
    entries = _flatten(pages)
    overlap_chars = chunk_size * overlap_ratio
    chunks: list[dict] = []
    start = 0

    while start < len(entries):
        # 1) Add lines until the chunk is full (always take at least one line)
        end = start
        size = 0
        while end < len(entries):
            line_length = len(entries[end]["text"]) + 1  # +1 for the newline
            if end > start and size + line_length > chunk_size:
                break
            size += line_length
            end += 1
        chunks.append(_make_chunk(entries[start:end]))

        if end >= len(entries):
            break

        # 2) Step back to create the overlap, but always move forward at least one line
        back = end
        overlap = 0
        while back > start + 1 and overlap < overlap_chars:
            back -= 1
            overlap += len(entries[back]["text"]) + 1
        start = back

    return chunks
