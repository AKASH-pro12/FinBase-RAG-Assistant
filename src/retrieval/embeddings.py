"""CPU-compatible Sentence Transformers embedding wrapper for BAAI/bge-small-en-v1.5."""

from __future__ import annotations

import threading
import time
from typing import Sequence

import numpy as np
from sentence_transformers import SentenceTransformer

from src.config import get_settings

_LOCK = threading.Lock()
_MODEL_CACHE: dict[str, SentenceTransformer] = {}


def get_embedding_model(model_name: str | None = None) -> SentenceTransformer:
    """Load and cache the SentenceTransformer model on CPU."""
    name = model_name or get_settings().embedding_model
    if name in _MODEL_CACHE:
        return _MODEL_CACHE[name]
    with _LOCK:
        if name not in _MODEL_CACHE:
            _MODEL_CACHE[name] = SentenceTransformer(name, device="cpu")
    return _MODEL_CACHE[name]


class EmbeddingService:
    """Thin wrapper generating L2-normalized embeddings with BGE query instruction support."""

    def __init__(
        self,
        model_name: str | None = None,
        query_instruction: str | None = None,
    ) -> None:
        settings = get_settings()
        self.model_name = model_name or settings.embedding_model
        self.query_instruction = (
            query_instruction if query_instruction is not None else settings.bge_query_instruction
        )
        self._model = get_embedding_model(self.model_name)

    @property
    def dimension(self) -> int:
        if hasattr(self._model, "get_embedding_dimension"):
            dim = self._model.get_embedding_dimension()
        else:
            dim = self._model.get_sentence_embedding_dimension()
        return int(dim) if dim is not None else 0

    def embed_documents(
        self,
        texts: Sequence[str],
        batch_size: int = 32,
    ) -> tuple[list[list[float]], float]:
        """Embed passage texts (without query prefix) and return (vectors, elapsed_seconds)."""
        start = time.perf_counter()
        vectors = self._model.encode(
            list(texts),
            batch_size=batch_size,
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        elapsed = time.perf_counter() - start
        return np.asarray(vectors, dtype=np.float32).tolist(), elapsed

    def embed_query(self, query: str) -> tuple[list[float], float]:
        """Embed a single user query (with BGE instruction prefix if using a BGE model)."""
        q_text = query.strip()
        if "bge-" in self.model_name.lower() and self.query_instruction:
            q_text = f"{self.query_instruction}{q_text}"
        start = time.perf_counter()
        vec = self._model.encode(
            [q_text],
            normalize_embeddings=True,
            show_progress_bar=False,
        )[0]
        elapsed = time.perf_counter() - start
        return np.asarray(vec, dtype=np.float32).tolist(), elapsed
