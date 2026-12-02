"""
document_loader.py - reads PDF / DOCX / TXT / MD files (from bytes, in memory)
and returns them as pages of non-empty lines.

Return format:  pages[0] is page 1, and pages[0][0] is its first non-empty line.
"""
import io
import logging
from pathlib import Path

logger = logging.getLogger(__name__)

SECTION_SIZE = 40  # DOCX/TXT/MD have no real pages, so we make a "section" every 40 lines

PDF_BATCH_PAGES = 10  # how many PDF pages are read before the file is re-opened (saves memory)


class DocumentError(Exception):
    """Raised when a file cannot be read. The message is safe to show to the user."""


def unit_for(filename: str) -> str:
    """PDFs have real pages; everything else uses virtual 'sections'."""
    return "Page" if filename.lower().endswith(".pdf") else "Section"


def clean_lines(text: str) -> list[str]:
    """Split text into lines, strip spaces, and drop empty lines."""
    return [line.strip() for line in text.splitlines() if line.strip()]


def _group_into_sections(lines: list[str]) -> list[list[str]]:
    """Cut one long list of lines into virtual pages of SECTION_SIZE lines."""
    return [lines[i : i + SECTION_SIZE] for i in range(0, len(lines), SECTION_SIZE)]


def _load_pdf(data: bytes) -> list[list[str]]:
    """
    Extract text page by page. Empty pages are kept so page numbers stay correct.

    Memory note: pdfplumber keeps everything it has read about a page until the file
    is closed, so a 100-page PDF can use over 1 GB. We re-open the file for every
    small batch of pages instead, which keeps memory low (about 140 MB in my test)
    and gives exactly the same text.
    """
    import pdfplumber  # imported here so the other file types work without it

    try:
        with pdfplumber.open(io.BytesIO(data)) as pdf:
            total_pages = len(pdf.pages)
        pages: list[list[str]] = []
        for start in range(0, total_pages, PDF_BATCH_PAGES):
            with pdfplumber.open(io.BytesIO(data)) as pdf:
                for page in pdf.pages[start : start + PDF_BATCH_PAGES]:
                    pages.append(clean_lines(page.extract_text() or ""))
        return pages
    except Exception as error:  # noqa: BLE001
        logger.warning("PDF read failed: %s", error)
        raise DocumentError(
            "Could not read this PDF. It may be corrupted or password-protected."
        ) from error


def _load_docx(data: bytes) -> list[str]:
    """Read paragraphs and tables of a Word file in the order they appear."""
    from docx import Document
    from docx.table import Table
    from docx.text.paragraph import Paragraph

    try:
        document = Document(io.BytesIO(data))
        lines: list[str] = []
        for child in document.element.body.iterchildren():
            if child.tag.endswith("}p"):  # a paragraph
                lines.extend(clean_lines(Paragraph(child, document).text))
            elif child.tag.endswith("}tbl"):  # a table: one line per row
                for row in Table(child, document).rows:
                    cells = [cell.text.strip() for cell in row.cells if cell.text.strip()]
                    if cells:
                        lines.append(" | ".join(cells))
        return lines
    except Exception as error:  # noqa: BLE001
        logger.warning("DOCX read failed: %s", error)
        raise DocumentError("Could not read this Word file. It may be corrupted.") from error


def _load_text(data: bytes) -> list[str]:
    """Read a plain text / markdown file (UTF-8 first, then a lenient fallback)."""
    try:
        text = data.decode("utf-8-sig")
    except UnicodeDecodeError:
        text = data.decode("latin-1")
    return clean_lines(text)


def load_document(filename: str, data: bytes) -> list[list[str]]:
    """Parse any supported file into pages of lines. Raises DocumentError on problems."""
    extension = Path(filename).suffix.lower()
    if extension == ".pdf":
        pages = _load_pdf(data)
    elif extension == ".docx":
        pages = _group_into_sections(_load_docx(data))
    elif extension in (".txt", ".md"):
        pages = _group_into_sections(_load_text(data))
    else:
        raise DocumentError("Unsupported file type. Please upload a PDF, DOCX, TXT or MD file.")

    if not any(pages):
        if extension == ".pdf":
            raise DocumentError(
                "This PDF has no selectable text. It is probably a scan or an image, "
                "and OCR is not supported yet. Try a PDF where you can select the text."
            )
        raise DocumentError("This file has no readable text.")
    return pages
