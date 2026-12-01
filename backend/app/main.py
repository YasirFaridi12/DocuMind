"""
main.py - the FastAPI app: API routes, friendly error messages, and the web page.

Routes are plain `def` (not `async def`) on purpose: they call slow, blocking
libraries (Qdrant, FastEmbed, Groq) and FastAPI runs plain functions in a thread
pool so the server stays responsive.

Privacy: every browser tab sends its own secret random ID in the "X-Session-Id" header.
Documents are stored under that ID and only that ID can list, ask about or delete them.
They are deleted automatically when the tab is closed or after a period of inactivity.
"""
import base64
import logging
import re
import secrets
import threading
import uuid
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import Depends, FastAPI, File, Header, HTTPException, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, Response
from fastapi.staticfiles import StaticFiles
from qdrant_client.http.exceptions import ResponseHandlingException, UnexpectedResponse

from app import chunker, config, document_loader, embeddings, rag_pipeline, vector_store
from app.document_loader import DocumentError, unit_for
from app.llm_client import LLMError
from app.schemas import (
    AskRequest,
    AskResponse,
    DocumentInfo,
    HealthResponse,
    LeaveRequest,
    UploadResponse,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
logger = logging.getLogger("documind")

ALLOWED_EXTENSIONS = {".pdf", ".docx", ".txt", ".md"}
# A session ID is a random value made by the browser (letters, digits, - and _)
SESSION_ID_PATTERN = re.compile(r"^[A-Za-z0-9_-]{16,64}$")
# These paths work without the password (uptime checks, and the "tab was closed" signal)
PASSWORD_FREE_PATHS = {"/api/health", "/api/session/leave"}


def _cleanup_loop(stop: threading.Event) -> None:
    """Runs in the background: every minute, delete documents whose time has run out."""
    while not stop.wait(config.CLEANUP_INTERVAL_SECONDS):
        try:
            vector_store.delete_expired()
        except Exception as error:  # noqa: BLE001 - never let the cleanup thread die
            logger.warning("Cleanup failed (will retry): %s", error)


@asynccontextmanager
async def lifespan(_app: FastAPI):
    """On startup: prepare Qdrant, remove leftovers, and start the cleanup job."""
    stop = threading.Event()
    try:
        vector_store.ensure_collection()
        # Anything that expired while the server was asleep or off is removed right away
        vector_store.delete_expired()
    except Exception as error:  # noqa: BLE001
        logger.error("Qdrant is not ready yet: %s (check .env and /api/health)", error)
    threading.Thread(target=_cleanup_loop, args=(stop,), daemon=True).start()
    yield
    stop.set()


app = FastAPI(title="DocuMind", lifespan=lifespan)

# CORS for local development (frontend is normally served by this same app anyway)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:8000", "http://127.0.0.1:8000",
                   "http://localhost:5500", "http://127.0.0.1:5500"],
    allow_methods=["*"],
    allow_headers=["*"],
)


# ---------- Optional password (set APP_PASSWORD when the app is public) ----------
def password_is_correct(authorization_header: str) -> bool:
    """Check the browser's 'Basic' sign-in. The username is ignored; only the password counts."""
    if not authorization_header.lower().startswith("basic "):
        return False
    try:
        decoded = base64.b64decode(authorization_header[6:]).decode("utf-8")
    except Exception:  # noqa: BLE001 - any broken header simply means "not signed in"
        return False
    _username, _colon, password = decoded.partition(":")
    # compare_digest takes the same time for right and wrong guesses (blocks timing tricks)
    return secrets.compare_digest(password.encode(), config.APP_PASSWORD.encode())


@app.middleware("http")
async def require_password(request: Request, call_next):
    """If APP_PASSWORD is set, every request needs it, except a few harmless paths."""
    if not config.APP_PASSWORD or request.method == "OPTIONS" or request.url.path in PASSWORD_FREE_PATHS:
        return await call_next(request)
    if password_is_correct(request.headers.get("authorization", "")):
        return await call_next(request)
    return Response("Password required", status_code=401,
                    headers={"WWW-Authenticate": 'Basic realm="DocuMind"'})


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


# ---------- The visitor's private session ----------
def require_session(x_session_id: str | None = Header(default=None)) -> str:
    """Read the visitor's secret ID from the X-Session-Id header (the browser adds it)."""
    if not x_session_id or not SESSION_ID_PATTERN.match(x_session_id):
        raise HTTPException(400, "Missing or invalid session. Please reload the page.")
    return x_session_id


# ---------- API routes ----------
@app.get("/api/health", response_model=HealthResponse)
def health() -> HealthResponse:
    """Tell the UI whether the keys are configured and Qdrant answers."""
    return HealthResponse(
        status="ok",
        groq_configured=bool(config.GROQ_API_KEY),
        qdrant_connected=vector_store.is_connected(),
    )


@app.post("/api/session/ping")
def session_ping(session_id: str = Depends(require_session)) -> dict:
    """The page is still open: keep this visitor's documents alive."""
    vector_store.touch_session(session_id)
    return {"ok": True}


@app.post("/api/session/leave")
def session_leave(request: LeaveRequest) -> dict:
    """
    The tab was closed (the browser sends this on its way out).
    The ID is in the body because the browser's 'beacon' cannot add headers.
    Documents are removed after a short delay, so a page refresh does not delete them:
    the reloaded page extends the deadline again.
    """
    if not SESSION_ID_PATTERN.match(request.session_id):
        raise HTTPException(400, "Invalid session.")
    vector_store.schedule_session_expiry(request.session_id, config.LEAVE_GRACE_SECONDS)
    return {"ok": True}


@app.post("/api/upload", response_model=UploadResponse)
def upload_document(file: UploadFile = File(...), session_id: str = Depends(require_session)) -> UploadResponse:
    """Read a file, split it into chunks, embed them and store them in Qdrant for this visitor."""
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
    vector_store.add_document(session_id, document_id, filename, len(pages), chunks, vectors)
    logger.info("Stored %s: %d pages, %d chunks", filename, len(pages), len(chunks))

    return UploadResponse(document_id=document_id, filename=filename, pages=len(pages),
                          chunks=len(chunks), unit=unit_for(filename))


@app.get("/api/documents", response_model=list[DocumentInfo])
def list_documents(session_id: str = Depends(require_session)) -> list[DocumentInfo]:
    """List this visitor's documents (newest first). Other visitors' documents are never included."""
    vector_store.ensure_collection()
    vector_store.touch_session(session_id)
    return [
        DocumentInfo(document_id=doc["document_id"], filename=doc["filename"],
                     pages=doc["total_pages"], chunks=doc["total_chunks"],
                     uploaded_at=doc["uploaded_at"], unit=unit_for(doc["filename"]))
        for doc in vector_store.list_documents(session_id)
    ]


@app.delete("/api/documents/{document_id}")
def delete_document(document_id: str, session_id: str = Depends(require_session)) -> dict:
    """Remove one of this visitor's documents and all of its vectors from Qdrant."""
    if not vector_store.document_exists(session_id, document_id):
        raise HTTPException(404, "Document not found. It may already be deleted.")
    vector_store.delete_document(session_id, document_id)
    return {"deleted": True}


@app.post("/api/ask", response_model=AskResponse)
def ask(request: AskRequest, session_id: str = Depends(require_session)) -> AskResponse:
    """Answer a question using only the chosen document (it must belong to this visitor)."""
    if not vector_store.document_exists(session_id, request.document_id):
        raise HTTPException(404, "Document not found. It may have expired after inactivity, "
                                 "so please upload it again.")
    vector_store.touch_session(session_id)
    return AskResponse(**rag_pipeline.ask_question(session_id, request.document_id, request.question.strip()))


# The web page. Mounted LAST so it never hides the /api routes above.
app.mount("/", StaticFiles(directory=config.FRONTEND_DIR, html=True), name="frontend")
