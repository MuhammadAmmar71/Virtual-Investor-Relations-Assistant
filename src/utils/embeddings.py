"""Compatibility re-exports; prefer src.utils.embedding_backend for new code."""

from src.utils.embedding_backend import (  # noqa: F401
    EmbeddingModelUnavailable,
    build_embedding_backend,
    get_stored_embed_tag,
    load_backend_for_retrieval,
    load_backend_from_tag,
    local_e5_model_id,
    record_embedding_model_used,
)
