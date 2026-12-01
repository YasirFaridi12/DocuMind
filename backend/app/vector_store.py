"""
vector_store.py - everything that talks to Qdrant Cloud.

Design
- ONE collection holds the chunks of ALL documents (cheaper than one collection each).
- Every point carries a "session_id": the secret random ID of the visitor's browser tab.
  All searches, lists and deletes filter on it, so visitors can never see each other's documents.
- Every point also carries "expires_at" (a Unix timestamp). A background job deletes points
  whose time has passed, so documents do not pile up and use storage.
"""
import logging
import time
import uuid
from datetime import datetime, timezone

from qdrant_client import QdrantClient
from qdrant_client.models import (
    Distance,
    FieldCondition,
    Filter,
    FilterSelector,
    IsEmptyCondition,
    MatchValue,
    PayloadField,
    PayloadSchemaType,
    PointStruct,
    Range,
    VectorParams,
)

from app import config

logger = logging.getLogger(__name__)

UPLOAD_BATCH_SIZE = 64
_client: QdrantClient | None = None  # created on first use, then reused

# Fields we filter on get an index, so Qdrant can find them quickly
REQUIRED_INDEXES = {
    "session_id": PayloadSchemaType.KEYWORD,
    "document_id": PayloadSchemaType.KEYWORD,
    "chunk_index": PayloadSchemaType.INTEGER,
    "expires_at": PayloadSchemaType.FLOAT,
}


def get_client() -> QdrantClient:
    """Create the Qdrant client once and reuse it."""
    global _client
    if _client is None:
        if not config.QDRANT_URL or not config.QDRANT_API_KEY:
            raise RuntimeError("QDRANT_URL or QDRANT_API_KEY is missing. Check your .env file.")
        _client = QdrantClient(url=config.QDRANT_URL, api_key=config.QDRANT_API_KEY, timeout=30)
    return _client


def is_connected() -> bool:
    """Return True if Qdrant Cloud answers (used by /api/health)."""
    try:
        get_client().get_collections()
        return True
    except Exception as error:  # noqa: BLE001 - we only want a yes/no here
        logger.warning("Qdrant connection check failed: %s", error)
        return False


def ensure_collection() -> None:
    """Create the collection if needed, and make sure every index we use exists."""
    client = get_client()
    if client.collection_exists(config.QDRANT_COLLECTION):
        existing = client.get_collection(config.QDRANT_COLLECTION).payload_schema or {}
    else:
        client.create_collection(
            collection_name=config.QDRANT_COLLECTION,
            vectors_config=VectorParams(size=config.EMBEDDING_DIM, distance=Distance.COSINE),
        )
        logger.info("Created Qdrant collection '%s'", config.QDRANT_COLLECTION)
        existing = {}
    for field, schema in REQUIRED_INDEXES.items():
        if field not in existing:
            client.create_payload_index(
                collection_name=config.QDRANT_COLLECTION, field_name=field, field_schema=schema
            )


# ---------- filters ----------
def _match(key: str, value: str) -> FieldCondition:
    return FieldCondition(key=key, match=MatchValue(value=value))


def _session_filter(session_id: str) -> Filter:
    """Matches only the points that belong to one visitor."""
    return Filter(must=[_match("session_id", session_id)])


def _document_filter(session_id: str, document_id: str) -> Filter:
    """Matches only one document of one visitor (both must match)."""
    return Filter(must=[_match("session_id", session_id), _match("document_id", document_id)])


# ---------- documents ----------
def add_document(
    session_id: str,
    document_id: str,
    filename: str,
    total_pages: int,
    chunks: list[dict],
    vectors: list[list[float]],
) -> None:
    """
    Store all chunks of a document for one visitor.
    Each chunk dict needs: text, line_map, page_start, line_start, page_end, line_end.
    """
    client = get_client()
    uploaded_at = datetime.now(timezone.utc).isoformat()
    expires_at = time.time() + config.SESSION_TTL_MINUTES * 60

    points = []
    for index, (chunk, vector) in enumerate(zip(chunks, vectors)):
        # uuid5 gives the same id for the same document+chunk (stable ids)
        point_id = str(uuid.uuid5(uuid.NAMESPACE_URL, f"{document_id}:{index}"))
        points.append(
            PointStruct(
                id=point_id,
                vector=vector,
                payload={
                    "session_id": session_id,
                    "expires_at": expires_at,
                    "document_id": document_id,
                    "filename": filename,
                    "chunk_index": index,
                    "total_chunks": len(chunks),
                    "total_pages": total_pages,
                    "uploaded_at": uploaded_at,
                    "text": chunk["text"],
                    "line_map": chunk["line_map"],  # Qdrant stores nested JSON as-is
                    "page_start": chunk["page_start"],
                    "line_start": chunk["line_start"],
                    "page_end": chunk["page_end"],
                    "line_end": chunk["line_end"],
                },
            )
        )

    try:
        for start in range(0, len(points), UPLOAD_BATCH_SIZE):
            client.upsert(
                collection_name=config.QDRANT_COLLECTION,
                points=points[start : start + UPLOAD_BATCH_SIZE],
                wait=True,
            )
    except Exception:
        # Never leave a half-uploaded document behind
        delete_document(session_id, document_id)
        raise


def search(session_id: str, document_id: str, query_vector: list[float], top_k: int) -> list[dict]:
    """Return the top_k most similar chunks of ONE document of ONE visitor (payload + 'score')."""
    response = get_client().query_points(
        collection_name=config.QDRANT_COLLECTION,
        query=query_vector,
        query_filter=_document_filter(session_id, document_id),
        limit=top_k,
        with_payload=True,
    )
    return [{**point.payload, "score": point.score} for point in response.points]


def list_documents(session_id: str) -> list[dict]:
    """List one visitor's documents by reading chunk number 0 of each one."""
    points, _next_page = get_client().scroll(
        collection_name=config.QDRANT_COLLECTION,
        scroll_filter=Filter(
            must=[_match("session_id", session_id),
                  FieldCondition(key="chunk_index", match=MatchValue(value=0))]
        ),
        limit=200,
        with_payload=["document_id", "filename", "total_pages", "total_chunks", "uploaded_at"],
        with_vectors=False,
    )
    documents = [point.payload for point in points]
    documents.sort(key=lambda doc: doc["uploaded_at"], reverse=True)  # newest first
    return documents


def document_exists(session_id: str, document_id: str) -> bool:
    """True if this visitor has at least one chunk of this document."""
    result = get_client().count(
        collection_name=config.QDRANT_COLLECTION,
        count_filter=_document_filter(session_id, document_id),
        exact=True,
    )
    return result.count > 0


def delete_document(session_id: str, document_id: str) -> None:
    """Delete every chunk of one document of one visitor."""
    get_client().delete(
        collection_name=config.QDRANT_COLLECTION,
        points_selector=FilterSelector(filter=_document_filter(session_id, document_id)),
        wait=True,
    )


# ---------- session lifetime ----------
def _set_expiry(session_id: str, expires_at: float) -> None:
    get_client().set_payload(
        collection_name=config.QDRANT_COLLECTION,
        payload={"expires_at": expires_at},
        points=_session_filter(session_id),
        wait=False,
    )


def touch_session(session_id: str) -> None:
    """The visitor is still here: push the deletion time of all their documents forward."""
    _set_expiry(session_id, time.time() + config.SESSION_TTL_MINUTES * 60)


def schedule_session_expiry(session_id: str, grace_seconds: int) -> None:
    """The visitor left: delete their documents soon (a short delay survives page refreshes)."""
    _set_expiry(session_id, time.time() + grace_seconds)


def delete_expired() -> int:
    """
    Delete every point whose time has passed, and every point with no expiry at all
    (left over from older versions, nobody can reach those). Returns how many were deleted.
    """
    expired = Filter(
        should=[  # "should" means: any one of these is enough
            FieldCondition(key="expires_at", range=Range(lt=time.time())),
            IsEmptyCondition(is_empty=PayloadField(key="expires_at")),
        ]
    )
    client = get_client()
    count = client.count(collection_name=config.QDRANT_COLLECTION, count_filter=expired, exact=True).count
    if count:
        client.delete(
            collection_name=config.QDRANT_COLLECTION,
            points_selector=FilterSelector(filter=expired),
            wait=True,
        )
        logger.info("Deleted %d expired chunks from Qdrant", count)
    return count
