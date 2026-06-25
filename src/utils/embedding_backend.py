"""
Embedding backends for RAG: Ollama (when a model supports /embeddings) or
local Sentence-Transformers multilingual E5 (fallback when Ollama cannot embed).

Stored tag format in data/processed/embedding_model.txt:
  ollama:<model_name>  |  local:<huggingface_model_id>
Legacy files with no colon are treated as ollama:<value>.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import List, Optional, Protocol, Tuple, runtime_checkable

import ollama
from ollama import ResponseError

_RECORD = Path("data/processed/embedding_model.txt")
_ST_MODELS: dict[str, object] = {}


class EmbeddingModelUnavailable(RuntimeError):
    """Raised when neither Ollama nor local E5 embedding can be used."""


def normalize_tag(tag: str) -> str:
    tag = (tag or "").strip()
    if not tag:
        return ""
    if ":" in tag:
        return tag
    return f"ollama:{tag}"


def get_stored_embed_tag() -> str:
    if _RECORD.exists():
        raw = _RECORD.read_text(encoding="utf-8").strip()
        return normalize_tag(raw) if raw else ""
    return ""


def record_embedding_model_used(tag: str) -> None:
    t = (tag or "").strip()
    t = normalize_tag(t) if t else ""
    _RECORD.parent.mkdir(parents=True, exist_ok=True)
    _RECORD.write_text(t, encoding="utf-8")


def _ollama_skippable(e: ResponseError) -> bool:
    code = getattr(e, "status_code", -1)
    msg = str(e).lower()
    if code == 404:
        return True
    if code == 500 and ("does not support" in msg or "embedding" in msg):
        return True
    return False


def _ollama_candidates(explicit: Optional[str]) -> List[str]:
    seen: set[str] = set()
    out: List[str] = []

    def add(name: Optional[str]) -> None:
        if not name or not str(name).strip():
            return
        s = str(name).strip()
        if s in seen:
            return
        seen.add(s)
        out.append(s)

    for raw in (
        explicit,
        os.environ.get("OLLAMA_EMBED_MODEL"),
        "nomic-embed-text",
        "mxbai-embed-large",
        os.environ.get("OLLAMA_CHAT_MODEL"),
        "qwen3:4b",
        "llama3.2",
    ):
        add(raw)
    return out


def local_e5_model_id() -> str:
    raw = os.environ.get("LOCAL_E5_MODEL", "intfloat/multilingual-e5-small")
    return (raw.strip() or "intfloat/multilingual-e5-small").strip()


def _get_sentence_transformer(model_id: str):
    if model_id not in _ST_MODELS:
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError as e:
            raise EmbeddingModelUnavailable(
                "Local E5 fallback requires sentence-transformers.\n"
                "  pip install sentence-transformers\n"
                "If pip pulls huge CUDA wheels, install CPU PyTorch first:\n"
                "  pip install torch --index-url https://download.pytorch.org/whl/cpu\n"
                "Then: pip install sentence-transformers\n"
                "Or fix Ollama embedding models: ollama pull nomic-embed-text"
            ) from e
        _ST_MODELS[model_id] = SentenceTransformer(model_id)
    return _ST_MODELS[model_id]


@runtime_checkable
class EmbeddingBackend(Protocol):
    def embed_texts(self, texts: List[str], batch_size: int = 32) -> List[List[float]]: ...

    def tag(self) -> str: ...


class OllamaBackend:
    def __init__(self, model: str) -> None:
        self.model = model

    def embed_texts(self, texts: List[str], batch_size: int = 16) -> List[List[float]]:
        _ = batch_size
        return [ollama.embeddings(model=self.model, prompt=t)["embedding"] for t in texts]

    def tag(self) -> str:
        return f"ollama:{self.model}"


class LocalE5Backend:
    def __init__(self, model_id: str) -> None:
        self.model_id = model_id
        self._model = _get_sentence_transformer(model_id)

    def embed_texts(self, texts: List[str], batch_size: int = 32) -> List[List[float]]:
        vecs = self._model.encode(
            texts,
            batch_size=batch_size,
            normalize_embeddings=True,
            show_progress_bar=len(texts) > 256,
        )
        return vecs.tolist()

    def tag(self) -> str:
        return f"local:{self.model_id}"


def try_ollama_backend(explicit: Optional[str]) -> Optional[Tuple[OllamaBackend, str]]:
    for m in _ollama_candidates(explicit):
        try:
            ollama.embeddings(model=m, prompt="ok")
            b = OllamaBackend(m)
            return b, b.tag()
        except ResponseError as e:
            if _ollama_skippable(e):
                continue
            raise
    return None


def build_embedding_backend(ollama_explicit: Optional[str] = None) -> Tuple[EmbeddingBackend, str]:
    """
    Prefer Ollama embedding-capable models; fall back to local multilingual E5.
    Returns (backend, tag) where tag is persisted for retrieval alignment.
    """
    explicit = ollama_explicit.strip() if ollama_explicit and ollama_explicit.strip() else None
    ollama_try = try_ollama_backend(explicit)
    if ollama_try:
        return ollama_try
    mid = local_e5_model_id()
    try:
        b = LocalE5Backend(mid)
        b.embed_texts(["warmup"], batch_size=8)
    except EmbeddingModelUnavailable:
        raise
    except Exception as e:
        raise EmbeddingModelUnavailable(
            f"Ollama embedding failed for all candidates, and local E5 model {mid!r} failed to load.\n"
            f"Error: {e}\n"
            "Install dependencies (see README) or run: ollama pull nomic-embed-text"
        ) from e
    return b, b.tag()


def load_backend_from_tag(tag: str) -> EmbeddingBackend:
    tag = normalize_tag(tag)
    if tag.startswith("ollama:"):
        return OllamaBackend(tag.split(":", 1)[1])
    if tag.startswith("local:"):
        return LocalE5Backend(tag.split(":", 1)[1])
    raise ValueError(f"Unknown embedding tag: {tag!r}")


def load_backend_for_retrieval(override_tag: Optional[str] = None) -> EmbeddingBackend:
    if override_tag and override_tag.strip():
        return load_backend_from_tag(normalize_tag(override_tag.strip()))
    stored = get_stored_embed_tag()
    if stored:
        return load_backend_from_tag(stored)
    b, _ = build_embedding_backend(None)
    return b
