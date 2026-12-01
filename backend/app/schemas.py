"""schemas.py - the shapes of data going in and out of the API (Pydantic models)."""
from pydantic import BaseModel, Field


class UploadResponse(BaseModel):
    document_id: str
    filename: str
    pages: int
    chunks: int
    unit: str  # "Page" for PDFs, "Section" for DOCX/TXT/MD


class DocumentInfo(BaseModel):
    document_id: str
    filename: str
    pages: int
    chunks: int
    uploaded_at: str
    unit: str


class AskRequest(BaseModel):
    document_id: str = Field(min_length=1, max_length=100)
    question: str = Field(min_length=3, max_length=1000)


class Citation(BaseModel):
    unit: str  # "Page" or "Section"
    page: int
    page_end: int
    line_start: int
    line_end: int
    quote: str  # the exact text the model quoted
    context: str  # the document line(s) that contain the quote


class AskResponse(BaseModel):
    answerable: bool
    answer: str
    citations: list[Citation]


class HealthResponse(BaseModel):
    status: str
    groq_configured: bool
    qdrant_connected: bool



class LeaveRequest(BaseModel):
    session_id: str = Field(min_length=1, max_length=100)
