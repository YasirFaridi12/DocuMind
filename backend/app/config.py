"""config.py - every setting lives here. Values come from the .env file."""
import os
from pathlib import Path

from dotenv import load_dotenv

# Project root = the "documind" folder (this file is documind/backend/app/config.py)
BASE_DIR = Path(__file__).resolve().parents[2]
FRONTEND_DIR = BASE_DIR / "frontend"
load_dotenv(BASE_DIR / ".env")

# --- Groq (the LLM) ---
GROQ_API_KEY = os.getenv("GROQ_API_KEY", "")
GROQ_MODEL = os.getenv("GROQ_MODEL", "openai/gpt-oss-20b")

# --- Qdrant Cloud (the vector database) ---
QDRANT_URL = os.getenv("QDRANT_URL", "")
QDRANT_API_KEY = os.getenv("QDRANT_API_KEY", "")
QDRANT_COLLECTION = os.getenv("QDRANT_COLLECTION", "documind_chunks")

# --- Embeddings (FastEmbed, runs locally on ONNX, no PyTorch) ---
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "BAAI/bge-small-en-v1.5")
# bge-small-en-v1.5 produces 384 numbers per text. If you change the model,
# change this too AND delete the old collection in the Qdrant dashboard
# (or set a new QDRANT_COLLECTION name), because vector sizes must match.
EMBEDDING_DIM = 384
# How many chunks are embedded at once. FastEmbed's default is 256, which can need
# gigabytes of memory. 16 is slower but safe on small servers (e.g. Render free: 512 MB).
EMBED_BATCH_SIZE = int(os.getenv("EMBED_BATCH_SIZE", "16"))
MODEL_CACHE_DIR = os.getenv("MODEL_CACHE_DIR", str(BASE_DIR / "data" / "model_cache"))

# --- RAG behaviour ---
TOP_K = int(os.getenv("TOP_K", "6"))
# Cosine similarity needed for the best chunk. Raise it if off-topic questions
# still get answered; lower it if valid questions return "I don't know".
MIN_SIMILARITY = float(os.getenv("MIN_SIMILARITY", "0.45"))
CHUNK_SIZE = int(os.getenv("CHUNK_SIZE", "800"))
MAX_UPLOAD_MB = int(os.getenv("MAX_UPLOAD_MB", "20"))

# --- Public hosting (optional password; leave empty for no password) ---
APP_PASSWORD = os.getenv("APP_PASSWORD", "")

# --- Private sessions (every visitor sees only their own documents) ---
# A visitor's documents are deleted this many minutes after their last activity.
SESSION_TTL_MINUTES = int(os.getenv("SESSION_TTL_MINUTES", "15"))
# When a tab is closed, its documents are deleted after this many seconds
# (a short delay, so a page refresh does not delete them).
LEAVE_GRACE_SECONDS = int(os.getenv("LEAVE_GRACE_SECONDS", "90"))
# How often the server looks for expired documents and deletes them from Qdrant.
CLEANUP_INTERVAL_SECONDS = int(os.getenv("CLEANUP_INTERVAL_SECONDS", "60"))
