"""embeddings.py - turns text into vectors with FastEmbed (ONNX, no PyTorch)."""
import logging
from functools import lru_cache
from pathlib import Path

from fastembed import TextEmbedding

from app import config

logger = logging.getLogger(__name__)


@lru_cache(maxsize=1)
def get_model() -> TextEmbedding:
    """Load the embedding model once. The first run downloads it to the cache folder."""
    logger.info("Loading embedding model %s ...", config.EMBEDDING_MODEL)
    Path(config.MODEL_CACHE_DIR).mkdir(parents=True, exist_ok=True)
    return TextEmbedding(
        model_name=config.EMBEDDING_MODEL,
        cache_dir=config.MODEL_CACHE_DIR,
    )


def embed_passages(texts: list[str]) -> list[list[float]]:
    """Embed document chunks (used at upload time)."""
    return [vector.tolist() for vector in get_model().passage_embed(texts, batch_size=config.EMBED_BATCH_SIZE)]


def embed_query(question: str) -> list[float]:
    """Embed a user question (used at question time)."""
    return next(iter(get_model().query_embed(question))).tolist()
