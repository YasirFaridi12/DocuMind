"""
conftest.py - shared test setup. Its location (the backend folder) also lets
pytest import the `app` package. Tests need NO internet, NO Groq key and NO
Qdrant Cloud: they use Qdrant's in-memory mode and a tiny fake embedder.
"""
import math
import re
import zlib

import pytest
from qdrant_client import QdrantClient

from app import config, embeddings, vector_store


def fake_vector(text: str) -> list[float]:
    """A cheap stand-in for the real embedding model: hash each word into 384 slots."""
    vector = [0.0] * config.EMBEDDING_DIM
    for word in re.findall(r"[a-z0-9]+", text.lower()):
        vector[zlib.crc32(word.encode()) % config.EMBEDDING_DIM] += 1.0
    length = math.sqrt(sum(v * v for v in vector)) or 1.0
    return [v / length for v in vector]


@pytest.fixture
def fake_backend(monkeypatch):
    """Use in-memory Qdrant + fake embeddings, and a low similarity threshold."""
    monkeypatch.setattr(vector_store, "_client", QdrantClient(":memory:"))
    monkeypatch.setattr(embeddings, "embed_passages", lambda texts: [fake_vector(t) for t in texts])
    monkeypatch.setattr(embeddings, "embed_query", fake_vector)
    monkeypatch.setattr(config, "MIN_SIMILARITY", 0.1)
    vector_store.ensure_collection()
    yield
