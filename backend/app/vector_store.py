"""
vector_store.py - everything that talks to Qdrant Cloud.

Design: ONE collection holds the chunks of ALL documents. Each point stores a
"document_id" in its payload and we filter on it. This is lighter on the free
tier than creating one collection per document.
"""
import logging
import uuid
from datetime import datetime, timezone

from qdrant_client import QdrantClient
from qdrant_client.models import (
    Distance,
    FieldCondition,
    Filter,
    FilterSelector,
    MatchValue,
    PayloadSchemaType,
    PointStruct,
    VectorParams,
)

from app import config

logger = logging.getLogger(__name__)

UPLOAD_BATCH_SIZE = 64
_client: QdrantClient | None = None  # created on first use, then reused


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
    """Create the collection (and its indexes) if it does not exist yet. Call at startup."""
    client = get_client()
    if client.collection_exists(config.QDRANT_COLLECTION):
        return

    client.create_collection(
        collection_name=config.QDRANT_COLLECTION,
        vectors_config=VectorParams(size=config.EMBEDDING_DIM, distance=Distance.COSINE),
    )
    # Indexes are created BEFORE any data is added, so filtering by document is fast.
    client.create_payload_index(
        collection_name=config.QDRANT_COLLECTION,
        field_name="document_id",
        field_schema=PayloadSchemaType.KEYWORD,
    )
    client.create_payload_index(
        collection_name=config.QDRANT_COLLECTION,
        field_name="chunk_index",
        field_schema=PayloadSchemaType.INTEGER,
    )
    logger.info("Created Qdrant collection '%s'", config.QDRANT_COLLECTION)


def _document_filter(document_id: str) -> Filter:
    """A filter that matches only the points of one document."""
    return Filter(must=[FieldCondition(key="document_id", match=MatchValue(value=document_id))])


def add_document(
    document_id: str,
    filename: str,
    total_pages: int,
    chunks: list[dict],
    vectors: list[list[float]],
) -> None:
    """
    Store all chunks of a document.
    Each chunk dict needs: text, line_map, page_start, line_start, page_end, line_end.
    """
    client = get_client()
    uploaded_at = datetime.now(timezone.utc).isoformat()

    points = []
    for index, (chunk, vector) in enumerate(zip(chunks, vectors)):
        # uuid5 gives the same id for the same document+chunk (stable ids)
        point_id = str(uuid.uuid5(uuid.NAMESPACE_URL, f"{document_id}:{index}"))
        points.append(
            PointStruct(
                id=point_id,
                vector=vector,
                payload={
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
        delete_document(document_id)
        raise


def search(document_id: str, query_vector: list[float], top_k: int) -> list[dict]:
    """Return the top_k most similar chunks of ONE document (payload + 'score')."""
    response = get_client().query_points(
        collection_name=config.QDRANT_COLLECTION,
        query=query_vector,
        query_filter=_document_filter(document_id),
        limit=top_k,
        with_payload=True,
    )
    return [{**point.payload, "score": point.score} for point in response.points]


def list_documents() -> list[dict]:
    """List uploaded documents by reading chunk number 0 of each one."""
    points, _next_page = get_client().scroll(
        collection_name=config.QDRANT_COLLECTION,
        scroll_filter=Filter(must=[FieldCondition(key="chunk_index", match=MatchValue(value=0))]),
        limit=200,
        with_payload=["document_id", "filename", "total_pages", "total_chunks", "uploaded_at"],
        with_vectors=False,
    )
    documents = [point.payload for point in points]
    documents.sort(key=lambda doc: doc["uploaded_at"], reverse=True)  # newest first
    return documents


def document_exists(document_id: str) -> bool:
    """True if at least one chunk of this document is stored."""
    result = get_client().count(
        collection_name=config.QDRANT_COLLECTION,
        count_filter=_document_filter(document_id),
        exact=True,
    )
    return result.count > 0


def delete_document(document_id: str) -> None:
    """Delete every chunk of one document."""
    get_client().delete(
        collection_name=config.QDRANT_COLLECTION,
        points_selector=FilterSelector(filter=_document_filter(document_id)),
        wait=True,
    )
