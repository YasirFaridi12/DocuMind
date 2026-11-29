"""
main.py - the FastAPI app: API routes, friendly error messages, and the web page.

Routes are plain `def` (not `async def`) on purpose: they call slow, blocking
libraries (Qdrant, FastEmbed, Groq) and FastAPI runs plain functions in a thread
pool so the server stays responsive.
"""
import logging
import uuid
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, File, HTTPException, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles
from qdrant_client.http.exceptions import ResponseHandlingException, UnexpectedResponse

from app import chunker, config, document_loader, embeddings, rag_pipeline, vector_store
from app.document_loader import DocumentError, unit_for
from app.llm_client import LLMError
from app.schemas import AskRequest, AskResponse, DocumentInfo, HealthResponse, UploadResponse

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
logger = logging.getLogger("documind")

ALLOWED_EXTENSIONS = {".pdf", ".docx", ".txt", ".md"}


@asynccontextmanager
async def lifespan(_app: FastAPI):
    """On startup, make sure the Qdrant collection exists. Don't crash if it can't."""
    try:
        vector_store.ensure_collection()
    except Exception as error:  # noqa: BLE001
        logger.error("Qdrant is not ready yet: %s (check .env and /api/health)", error)
    yield


app = FastAPI(title="DocuMind", lifespan=lifespan)

# CORS for local development (frontend is normally served by this same app anyway)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:8000", "http://127.0.0.1:8000",
                   "http://localhost:5500", "http://127.0.0.1:5500"],
    allow_methods=["*"],
    allow_headers=["*"],
)


# ---------- Friendly error messages ----------
def error_response(message: str, status_code: int) -> JSONResponse:
    """All errors use the same shape: {"detail": "message"}. The UI shows `detail`."""
    return JSONResponse(status_code=status_code, content={"detail": message})


@app.exception_handler(DocumentError)
def handle_document_error(_request: Request, error: DocumentError):
    return error_response(str(error), 422)


@app.exception_handler(LLMError)
def handle_llm_error(_request: Request, error: LLMError):
    return error_response(str(error), error.status_code)


@app.exception_handler(UnexpectedResponse)
def handle_qdrant_response_error(_request: Request, error: UnexpectedResponse):
    logger.error("Qdrant error: %s", error)
    if error.status_code in (401, 403):
        return error_response("Qdrant rejected your API key. Check QDRANT_API_KEY in .env "
                              "(it may be wrong or expired).", 502)
    return error_response(f"Qdrant returned an error (status {error.status_code}).", 502)


@app.exception_handler(ResponseHandlingException)
def handle_qdrant_connection_error(_request: Request, error: ResponseHandlingException):
    logger.error("Qdrant connection error: %s", error)
    return error_response("Could not reach Qdrant Cloud. Check QDRANT_URL in .env. Free clusters "
                          "are suspended after a week of inactivity, so you may need to reactivate "
                          "yours in the Qdrant dashboard.", 503)


@app.exception_handler(RuntimeError)
def handle_config_error(_request: Request, error: RuntimeError):
    return error_response(str(error), 500)


# ---------- API routes ----------
@app.get("/api/health", response_model=HealthResponse)
def health() -> HealthResponse:
    """Tell the UI whether the keys are configured and Qdrant answers."""
    return HealthResponse(
        status="ok",
        groq_configured=bool(config.GROQ_API_KEY),
        qdrant_connected=vector_store.is_connected(),
    )


@app.post("/api/upload", response_model=UploadResponse)
def upload_document(file: UploadFile = File(...)) -> UploadResponse:
    """Read a file, split it into chunks, embed them and store them in Qdrant."""
    filename = Path(file.filename or "document").name
    if Path(filename).suffix.lower() not in ALLOWED_EXTENSIONS:
        raise HTTPException(400, "Unsupported file type. Please upload a PDF, DOCX, TXT or MD file.")

    max_bytes = config.MAX_UPLOAD_MB * 1024 * 1024
    data = file.file.read(max_bytes + 1)  # read one extra byte to detect "too big"
    if len(data) > max_bytes:
        raise HTTPException(413, f"File is too large. The limit is {config.MAX_UPLOAD_MB} MB.")
    if not data:
        raise HTTPException(400, "The file is empty.")

    pages = document_loader.load_document(filename, data)
    chunks = chunker.chunk_pages(pages, config.CHUNK_SIZE)
    vectors = embeddings.embed_passages([chunk["text"] for chunk in chunks])

    vector_store.ensure_collection()
    document_id = uuid.uuid4().hex
    vector_store.add_document(document_id, filename, len(pages), chunks, vectors)
    logger.info("Stored %s: %d pages, %d chunks", filename, len(pages), len(chunks))

    return UploadResponse(document_id=document_id, filename=filename, pages=len(pages),
                          chunks=len(chunks), unit=unit_for(filename))


@app.get("/api/documents", response_model=list[DocumentInfo])
def list_documents() -> list[DocumentInfo]:
    """List every uploaded document (newest first)."""
    vector_store.ensure_collection()
    return [
        DocumentInfo(document_id=doc["document_id"], filename=doc["filename"],
                     pages=doc["total_pages"], chunks=doc["total_chunks"],
                     uploaded_at=doc["uploaded_at"], unit=unit_for(doc["filename"]))
        for doc in vector_store.list_documents()
    ]


@app.delete("/api/documents/{document_id}")
def delete_document(document_id: str) -> dict:
    """Remove a document and all of its vectors from Qdrant."""
    if not vector_store.document_exists(document_id):
        raise HTTPException(404, "Document not found. It may already be deleted.")
    vector_store.delete_document(document_id)
    return {"deleted": True}


@app.post("/api/ask", response_model=AskResponse)
def ask(request: AskRequest) -> AskResponse:
    """Answer a question using only the chosen document."""
    if not vector_store.document_exists(request.document_id):
        raise HTTPException(404, "Document not found. Upload it again or pick another one.")
    return AskResponse(**rag_pipeline.ask_question(request.document_id, request.question.strip()))


# The web page. Mounted LAST so it never hides the /api routes above.
app.mount("/", StaticFiles(directory=config.FRONTEND_DIR, html=True), name="frontend")
